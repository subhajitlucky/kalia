"""Private Kaggle pilot. Run from the repository root with PYTHONPATH=."""
import hashlib
import json
from pathlib import Path
import random
import time

from tools.kalia_sft_data_kernel import dolly_records, dedup, pick_split

TOKENIZER = Path("docs/results/ktok-v0/ktok_32k.json")
DOLLY = "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a/databricks-dolly-15k.jsonl"
DOLLY_SHA = "2df9083338b4abd6bceb5635764dab5d833b393b55759dffb0959b6fcbf794ec"
SEED = 1412


def prepare(rows, tok):
    records, _ = dedup(dolly_records(rows))
    train, dev, seen = [], [], set()
    for r in records:
        if r["category"] not in ("open_qa", "general_qa", "classification", "brainstorming"):
            continue
        key = " ".join(r["user"].casefold().split())
        if key in seen:
            continue
        seen.add(key)
        x = tok.encode("User: " + r["user"] + "\nAssistant:").ids
        y = tok.encode(" " + r["assistant"]).ids
        if not y or 0 in x+y or len(x)+len(y) > 256:
            continue
        split = pick_split(r["key"], val_frac=.05, test_frac=0)
        (dev if split == "val" else train).append((x, y, r["category"], r["key"]))
    random.Random(SEED).shuffle(train)
    pairs = []
    for cat in sorted({r[2] for r in dev}):
        group = sorted((r for r in dev if r[2] == cat), key=lambda r: len(r[1]))
        for a, b in zip(group[::2], group[1::2]):
            if a[1] != b[1]:
                pairs.append((a, b))
    return train[:6144], pairs


def examples(pairs):
    for a, b in pairs:
        for prompt, answer in ((a,a), (a,b), (b,b), (b,a)):
            yield prompt[0], answer[1]


def batch(rows):
    import torch
    tokens = torch.nn.utils.rnn.pad_sequence(
        [torch.tensor(x+y+[0]) for x,y in rows], batch_first=True).cuda()
    labels = tokens[:, 1:].clone()
    for i,(x,y) in enumerate(rows):
        labels[i,:len(x)-1] = -100
        labels[i,len(x)+len(y):] = -100
    return tokens[:,:-1], labels


def losses(model, rows, train=False):
    import torch
    x, labels = batch(rows)
    if not train:
        labels[torch.arange(len(rows)), [len(x)+len(y)-1 for x,y in rows]] = -100
    with torch.autocast("cuda", dtype=torch.float16):
        logits = model(x)[0]
        ce = torch.nn.functional.cross_entropy(logits.transpose(1,2), labels, reduction="none")
    return ce.sum(1) / (labels != -100).sum(1)


def evaluate(model, pairs, wiki):
    import torch
    import numpy as np
    model.eval()
    rows = list(examples(pairs))
    with torch.inference_mode():
        scores = torch.cat([losses(model, rows[i:i+8]) for i in range(0,len(rows),8)])
        scores = scores.cpu().numpy().reshape(-1,4)
        windows = []
        with torch.autocast("cuda", dtype=torch.float16):
            for i in np.linspace(0,len(wiki)-2049,20,dtype=int):
                x = torch.tensor(wiki[i:i+2049].astype(np.int64), device="cuda")[None]
                windows.append(model(x[:,:-1], x[:,1:])[1].item())
    if not np.isfinite(scores).all() or not np.isfinite(windows).all():
        raise ValueError("non-finite evaluation")
    margin = scores[:,1::2].sum(1)-scores[:,::2].sum(1)
    return dict(wiki=float(np.mean(windows)), windows=windows, scores=scores.tolist(),
                accuracy=float((margin>0).mean()), nll=float(scores[:,::2].mean()))


def main():
    import requests
    import numpy as np
    import torch
    from tokenizers import Tokenizer
    from model import GPT, GPTConfig
    from tools.train_150m_wide_session import download, SHARDS
    import pyarrow.parquet as pq
    start = time.monotonic()
    torch.manual_seed(SEED)
    parent, = Path("/kaggle/input").rglob("ckpt.pt")
    with parent.open("rb") as f:
        parent_sha = hashlib.file_digest(f, "sha256").hexdigest()
    ck = torch.load(parent, map_location="cpu", weights_only=True)
    assert (ck["step"],ck["tokens"]) == (7834,256704512)
    base = ck["model"]
    config = ck["config"]["model"]
    del ck
    model = GPT(GPTConfig(**config)).cuda()
    model.load_state_dict(base)
    assert hashlib.sha256(TOKENIZER.read_bytes()).hexdigest() == "0b909069ec48d67678b7bf015bf8c58818de9f94ce59d54705b2372f1cdb9a5b"
    tok = Tokenizer.from_file(str(TOKENIZER))
    response = requests.get(DOLLY,timeout=90)
    response.raise_for_status()
    assert hashlib.sha256(response.content).hexdigest() == DOLLY_SHA
    train, pairs = prepare(map(json.loads,response.content.splitlines()), tok)
    assert len(train)==6144 and len(pairs)==214
    path = Path("/tmp/validation.parquet")
    name = "validation-00000-of-00001"
    download(name,SHARDS[name],path)
    wiki = np.array(tok.encode("".join(pq.read_table(path)["text"].to_pylist())).ids)
    out = Path("/kaggle/working")
    report = dict(parent_sha=parent_sha, seed=SEED, train_keys=[r[3] for r in train],
                  pairs=[[a[2],a[3],b[3]] for a,b in pairs], dolly_sha=DOLLY_SHA)
    def record(arm):
        metrics = evaluate(model,pairs,wiki)
        print(arm, metrics["wiki"], metrics["accuracy"], metrics["nll"], flush=True)
        report[arm] = metrics
        (out/"transfer.json").write_text(json.dumps(report))
    record("base")
    assert abs(report["base"]["wiki"]-3.08282747)<.01
    model.train()
    opt = torch.optim.AdamW(model.parameters(),lr=2e-5,weight_decay=.01)
    scaler = torch.amp.GradScaler("cuda",init_scale=256)
    steps = 0
    for i in range(0,len(train),16):
        opt.zero_grad(set_to_none=True)
        rows = [(x,y) for x,y,_,_ in train[i:i+16]]
        for part in (rows[:8],rows[8:]):
            loss = losses(model,part,True).mean()/2
            scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        scaler.step(opt)
        scaler.update()
        steps += 1
        if steps%64==0:
            print(steps, time.monotonic()-start, flush=True)
    report.update(steps=steps, train_tokens=sum(len(x)+len(y) for x,y,_,_ in train))
    torch.save(dict(model=model.state_dict(),config={"model":config},parent_sha=parent_sha,
                    sft_steps=steps),out/"sft.pt")
    record("full")
    with torch.no_grad():
        for name,p in model.named_parameters():
            p.lerp_(base[name].to(p.device),.5)
    record("half")


if __name__ == "__main__":
    main()
