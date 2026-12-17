"""One inference-ready output selected from compatible Wide weights, no training."""
import json
from pathlib import Path
import numpy as np

PARENT = "92e419a249c26758a841baef6356ee49008bdfb9dea4f6ee5a7ef8ba1906606f"
ARMS = ("base","upper","quarter")
OUT = Path("/kaggle/working")


def coefficient(arm,name):
    if arm=="base":
        return 0.
    if arm=="quarter":
        return .25
    if arm!="upper":
        raise ValueError(arm)
    if name.startswith("norm_f.") or (name.startswith("blocks.") and int(name.split(".")[1])>=8):
        return .25
    return 0.


def select(metrics):
    base = metrics["base"]
    accepted = []
    for arm in ARMS[1:]:
        m = metrics[arm]
        if not all(np.isfinite(m[k]) for k in ("nll","wiki","academic","accuracy")):
            raise ValueError("invalid scores")
        if (m["nll"] <= base["nll"]-.20 and m["wiki"] <= base["wiki"]+.02
                and m["academic"]<=base["academic"]+.02 and m["accuracy"]>=base["accuracy"]-.01):
            accepted.append(arm)
    return min(accepted,key=lambda a:metrics[a]["nll"],default="base")


def main():
    import torch
    import requests
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    from model import GPT,GPTConfig
    from tools.wide_corpus import sha,TOKENIZER
    from tools.wide_transfer import DOLLY,DOLLY_SHA,prepare,evaluate
    from tools.train_150m_wide_session import download,SHARDS
    import hashlib

    def source(name):
        path, = Path("/kaggle/input").rglob(name)
        return path

    parent = source("ckpt.pt")
    assert sha(parent)==PARENT
    ck = torch.load(parent,map_location="cpu",weights_only=True)
    config = ck["config"]["model"]
    base = ck["model"]
    del ck
    target = source("sft.pt")
    sft = torch.load(target,map_location="cpu",weights_only=True)
    assert sft["parent_sha"]==PARENT and sft["sft_steps"]==384 and sft["config"]["model"]==config
    tuned = sft["model"]
    assert base.keys()==tuned.keys()
    torch.set_num_threads(2)
    net = GPT(GPTConfig(**config)).cuda().eval()
    token_path = Path("docs/results/ktok-v0/ktok_32k.json")
    assert sha(token_path)==TOKENIZER
    tok = Tokenizer.from_file(str(token_path))
    response = requests.get(DOLLY,timeout=90)
    response.raise_for_status()
    assert hashlib.sha256(response.content).hexdigest()==DOLLY_SHA
    _,pairs = prepare(map(json.loads,response.content.splitlines()),tok)
    prior = json.loads(source("transfer.json").read_text())
    assert prior["pairs"]==[[a[2],a[3],b[3]] for a,b in pairs]
    name="validation-00000-of-00001"
    download(name,SHARDS[name],Path("wiki.parquet"))
    wiki = np.array(tok.encode("".join(pq.read_table("wiki.parquet")["text"].to_pylist())).ids)
    meta = json.loads(source("academic.json").read_text())
    assert meta["policy"]=="academic-ccby-v1" and meta["tokenizer"]==TOKENIZER
    path = source("academic-dev.bin")
    assert sha(path)==meta["dev_sha"]
    assert meta["dev_sha"]=="a7897c80cce072a1a21e38a066a3039ebc3dbc343f51c66a95ecb4f50066e8e4"
    docs = np.fromfile(path,dtype="<u2").reshape(-1,257)
    assert len(docs)>=128
    # Reserve the second half for independent architecture comparisons.
    docs = docs[:len(docs)//2]
    metrics = {}

    def apply(arm):
        changes = 0
        state = {}
        for key,p in base.items():
            q = tuned[key]
            assert p.shape==q.shape and p.dtype==q.dtype and p.isfinite().all() and q.isfinite().all()
            alpha = coefficient(arm,key)
            state[key] = torch.lerp(p,q,alpha) if alpha else p
            changes += int(not torch.equal(p,state[key]))
        assert torch.equal(state["tok_emb.weight"],state["lm_head.weight"])
        net.load_state_dict(state,strict=True)
        return changes

    for arm in ARMS:
        changes = apply(arm)
        m = evaluate(net,pairs,wiki)
        with torch.inference_mode(),torch.autocast("cuda",dtype=torch.float16):
            m["academic_rows"] = []
            for i in range(0,len(docs),8):
                x = torch.tensor(docs[i:i+8].astype(np.int64),device="cuda")
                logits = net(x[:,:-1])[0]
                ce = torch.nn.functional.cross_entropy(logits.transpose(1,2),x[:,1:],reduction="none")
                m["academic_rows"].extend(ce.mean(1).tolist())
        m.update(academic=float(np.mean(m["academic_rows"])),changed_tensors=changes)
        metrics[arm] = m
        print(arm,m["wiki"],m["academic"],m["nll"],changes,flush=True)
    assert abs(metrics["base"]["wiki"]-3.08282747)<.01
    assert abs(metrics["base"]["nll"]-6.177571)<.01
    selected=select(metrics)
    apply(selected)
    report=dict(parent=PARENT,sft=sha(target),selected=selected,metrics=metrics,dev_sha=meta["dev_sha"])
    if selected!="base":
        dest = OUT/"merged.pt"
        torch.save(dict(model=net.state_dict(),config={"model":config},lineage=[PARENT,report["sft"]],
                        merge=selected,pretrain_tokens=256704512),dest)
        check = torch.load(dest,map_location="cpu",weights_only=True)
        assert all(torch.equal(p.cpu(),check["model"][k]) for k,p in net.state_dict().items())
        report["merged_sha"]=sha(dest)
    (OUT/"merge.json").write_text(json.dumps(report))
    print("selected",selected,flush=True)


if __name__=="__main__":
    main()
