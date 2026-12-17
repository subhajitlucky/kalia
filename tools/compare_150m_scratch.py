"""Paired K-Tok scratch experiment. Run with the repository root on PYTHONPATH."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import torch
import yaml
from tokenizers import Tokenizer

from model import GPT, GPTConfig
from train import lr_scale

ROOT = Path(__file__).resolve().parents[1]
TOKENIZER = ROOT / "docs/results/ktok-v0/ktok_32k.json"
REV = "b08601e04326c79dfdd32d625aee71d232d685c3"
HASHES = {
    "train": "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7",
    "validation": "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c",
}


def prepare(folder):
    import pyarrow.parquet as pq
    import requests

    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    for split, digest in HASHES.items():
        name = f"{split}-00000-of-00001.parquet"
        url = f"https://huggingface.co/datasets/Salesforce/wikitext/resolve/{REV}/wikitext-2-raw-v1/{name}"
        response = requests.get(url, timeout=90)
        response.raise_for_status()
        if hashlib.sha256(response.content).hexdigest() != digest:
            raise ValueError(f"Unexpected {split} data digest")
        parquet = folder / name
        parquet.write_bytes(response.content)
        lines = pq.read_table(parquet, columns=["text"])["text"].to_pylist()
        ids = tokenizer.encode("".join(lines)).ids
        np.save(folder / f"{split}.npy", np.asarray(ids, dtype=np.uint16))


@torch.no_grad()
def equation_probe(model):
    tokenizer = Tokenizer.from_file(str(TOKENIZER))
    questions = json.loads((ROOT / "eval/school_math_v1/dev.json").read_text())
    rows = []
    for item in questions:
        prompt = tokenizer.encode(f"Question: {item['q']}\nEquation:").ids
        x = torch.tensor([prompt], device="cuda")
        for _ in range(32):
            with torch.autocast("cuda", dtype=torch.float16):
                logits, _ = model(x)
            token = logits[:, -1].argmax(dim=-1, keepdim=True)
            x = torch.cat((x, token), dim=1)
            answer = tokenizer.decode(x[0, len(prompt):].tolist())
            if token.item() == 0 or "\n" in answer.strip(" "):
                break
        answer = answer.partition("\n")[0].strip()
        rows.append(dict(id=item["id"], predicted=answer, expected=item["eq"],
                         exact="".join(answer.split()) == "".join(item["eq"].split())))
    return rows


def run(arm, folder):
    config = yaml.safe_load((ROOT / f"configs/kalia-150m-{arm}.yaml").read_text())
    c = config["train"]
    torch.manual_seed(c["seed"])
    model = GPT(GPTConfig(**config["model"])).cuda()
    optim = torch.optim.AdamW(model.parameters(), lr=c["learning_rate"], fused=True,
                              betas=(c["beta1"], c["beta2"]), weight_decay=c["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", init_scale=1024)
    length = model.cfg.context_len
    train, val = [np.load(folder / f"{s}.npy") for s in HASHES]
    rng = np.random.default_rng(c["seed"])
    starts = rng.integers(0, len(train)-length, size=(c["max_steps"], c["grad_accum_steps"]))
    val_starts = np.linspace(0, len(val)-length-1, c["eval_steps"], dtype=int)
    def loss_for(tokens, offset):
        x = torch.from_numpy(tokens[offset:offset+length+1].astype(np.int64)).cuda()[None]
        with torch.autocast("cuda", dtype=torch.float16):
            return model(x[:, :-1], x[:, 1:])[1]

    report = dict(arm=arm, config=config, gpu=torch.cuda.get_device_name(),
                  parameters=sum(p.numel() for p in model.parameters()),
                  revision=REV, train_tokens_available=len(train), val_tokens_available=len(val),
                  train_windows_sha256=hashlib.sha256(starts.tobytes()).hexdigest(), validation={})
    elapsed = 0.
    skips = 0
    for step, offsets in enumerate(starts, 1):
        timer = time.monotonic()
        for group in optim.param_groups:
            group["lr"] = c["learning_rate"] * lr_scale(step-1, c)
        while True:
            optim.zero_grad(set_to_none=True)
            for offset in offsets:
                scaler.scale(loss_for(train, offset)/len(offsets)).backward()
            scaler.unscale_(optim)
            torch.nn.utils.clip_grad_norm_(model.parameters(), c["grad_clip"])
            scale = scaler.get_scale()
            scaler.step(optim)
            scaler.update()
            if scaler.get_scale() >= scale:
                break
            skips += 1
            if skips > 12:
                raise RuntimeError("Too many skipped updates")
        torch.cuda.synchronize()
        elapsed += time.monotonic()-timer
        if step % c["log_interval"] == 0:
            print(arm, step, round(elapsed, 1), flush=True)
        if step % c["eval_interval"] == 0:
            model.eval()
            with torch.no_grad():
                report["validation"][step] = [loss_for(val, i).item() for i in val_starts]
            model.train()
    report.update(tokens=starts.size*length, train_seconds=elapsed, skipped_updates=skips,
                  peak_allocated_bytes=torch.cuda.max_memory_allocated())
    model.eval()
    torch.save(dict(model=model.state_dict(), config=config), f"{arm}.pt")
    report["equations"] = equation_probe(model)
    Path(f"{arm}.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    if len(sys.argv) == 3:
        run(sys.argv[1], Path(sys.argv[2]))
    else:
        if torch.cuda.device_count() < 1:
            raise RuntimeError("Paired run requires CUDA")
        with tempfile.TemporaryDirectory() as tmp:
            prepare(Path(tmp))
            if torch.cuda.device_count() == 1:
                for arm in ("wide", "deep"):
                    subprocess.run([sys.executable, __file__, arm, tmp], check=True)
            else:
                workers = [subprocess.Popen([sys.executable, __file__, arm, tmp],
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(device)))
                           for device, arm in enumerate(("wide", "deep"))]
                if any([p.wait() for p in workers]):
                    raise RuntimeError("A pilot worker failed")
