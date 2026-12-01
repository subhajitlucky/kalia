"""Kaggle GPU: 10M-token diverse-data pilot on the clean 150M.

Controlled comparison to the four-template smoke: same base, same ~10M-token
budget, but v2's 27 compositional families. Trains for at most 6 minutes, then
evaluates 60 held-out N1 problems directly. No tools, no base overwrite.
"""

from __future__ import annotations

import glob
import json
import os
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path

import torch

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

HF_BASE = "kalia-lm/kalia-v150-run"
HF_DATA = "kalia-lm/kalia-n4-data"
HF_OUT = "kalia-lm/kalia-n4-diverse-10m"
MAX_MINUTES = 6
N_EVAL_PER_TEMPLATE = 30
MAX_NEW = 96

NAMES = ["Alice", "Bob", "Chen", "Dara", "Eli", "Fatima", "Gita", "Hugo"]
TEMPLATES = [
    ("{name} has {a} stickers, buys {b} more, then gives away {c}. "
     "How many stickers does {name} have left?",
     lambda a, b, c: a + b - c),
    ("{name} has {a} coins and {other} has {b}. "
     "How many more coins does {name} have?",
     lambda a, b, c: a - b),
]


def find_code_root() -> str:
    hits = sorted(glob.glob("/kaggle/input/**/train.py", recursive=True))
    preferred = [p for p in hits if "/kalia-code-dev/" in p]
    assert preferred, f"kalia-code-dev not attached: {hits}"
    return os.path.dirname(preferred[0])


def find_token() -> str:
    token = os.environ.get("HF_TOKEN")
    if token:
        return token
    for p in sorted(glob.glob("/kaggle/input/**/token.txt", recursive=True)):
        if "kalia-hf-token" in p:
            return Path(p).read_text().strip()
    raise SystemExit("HF token unavailable")


def make_eval(seed=2026):
    rng = random.Random(seed)
    out = []
    for templ, fn in TEMPLATES:
        for _ in range(N_EVAL_PER_TEMPLATE):
            name = rng.choice(NAMES)
            other = rng.choice([x for x in NAMES if x != name])
            if "more coins" in templ:
                a = rng.randint(10, 90)
                b = rng.randint(1, a - 1)
                c = 0
            else:
                a = rng.randint(10, 80)
                b = rng.randint(2, 30)
                c = rng.randint(1, a + b)
            q = templ.format(name=name, other=other, a=a, b=b, c=c)
            out.append((q, int(fn(a, b, c)), "two_step" if "stickers" in templ else "compare"))
    rng.shuffle(out)
    return out


def main() -> None:
    token = find_token()
    os.environ["HF_TOKEN"] = token
    code_root = find_code_root()
    work = "/kaggle/working/kalia"
    if not os.path.exists(work):
        shutil.copytree(code_root, work)
    os.chdir(work)
    sys.path.insert(0, work)
    for req in ("train.py", "model.py", "optim.py", "data.py"):
        assert os.path.exists(req), f"{req} missing"

    from huggingface_hub import HfApi, hf_hub_download

    data_dir = Path("/kaggle/working/n4data")
    data_dir.mkdir(parents=True, exist_ok=True)
    for name in ("train.bin", "val.bin"):
        p = hf_hub_download(HF_DATA, f"v2/{name}", repo_type="dataset",
                            token=token, local_dir=str(data_dir))
        src = Path(p)
        dest = data_dir / name
        if src != dest:
            shutil.move(str(src), str(dest))
        print("data", name, dest.stat().st_size, flush=True)
    base_ckpt = hf_hub_download(HF_BASE, "checkpoints/ckpt.pt", token=token,
                                local_dir="/kaggle/working/base")
    print("base", base_ckpt, flush=True)

    config = Path("/kaggle/working/diverse10m.yaml")
    config.write_text('''model:
  vocab_size: 50257
  n_layer: 38
  n_head: 8
  n_embd: 512
  context_len: 1024
  dropout: 0.0
  qk_norm: true
  logit_softcap: 30.0
train:
  optimizer: muon
  muon_learning_rate: 0.005
  muon_momentum: 0.95
  muon_weight_decay: 0.0
  ns_steps: 5
  micro_batch_size: 2
  grad_accum_steps: 8
  max_steps: 305
  update_budget: 305
  learning_rate: 1.0e-4
  min_lr_ratio: 0.1
  warmup_steps: 20
  weight_decay: 0.1
  beta1: 0.9
  beta2: 0.95
  grad_clip: 1.0
  eval_interval: 1000
  eval_steps: 10
  sample_interval: 0
  sample_tokens: 80
  checkpoint_interval_minutes: 0
  log_interval: 10
  seed: 2026
  rewarm: true
''')
    cmd = [sys.executable, "train.py",
           "--config", str(config),
           "--data-dir", str(data_dir),
           "--out-dir", "/kaggle/working/out",
           "--resume-from", base_ckpt,
           "--max-minutes", str(MAX_MINUTES)]
    if torch.cuda.device_count() >= 2:
        cmd = [sys.executable, "-m", "torch.distributed.run",
               "--nproc_per_node", str(torch.cuda.device_count())] + cmd[1:]
    print("running:", cmd, flush=True)
    subprocess.run(cmd, check=True)

    ckpt = Path("/kaggle/working/out/ckpt.pt")
    assert ckpt.exists(), "no checkpoint"
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    from model import GPT, GPTConfig
    cfg = GPTConfig(**payload["config"]["model"])
    model = GPT(cfg)
    model.load_state_dict(payload["model"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert device == "cuda"
    model = model.to(device).half().eval()

    import tiktoken
    enc = tiktoken.get_encoding("gpt2")

    def generate(prompt: str) -> str:
        ids = torch.tensor([enc.encode_ordinary(prompt)], dtype=torch.long,
                           device=device)
        with torch.inference_mode():
            out = model.generate(ids, max_new_tokens=MAX_NEW,
                                 temperature=1.0, top_k=1)
        return enc.decode(out[0, ids.size(1):].tolist())

    rows = []
    for q, gold, label in make_eval():
        text = generate(f"Q: {q}\nA:")
        m = re.search(r"The answer is\s*(-?\d+)", text)
        pred = int(m.group(1)) if m else None
        rows.append({"q": q, "gold": gold, "pred": pred, "ok": pred == gold,
                     "format_ok": m is not None, "template": label, "raw": text})

    n = len(rows)
    by_template = {}
    for row in rows:
        d = by_template.setdefault(row["template"], {"n": 0, "ok": 0})
        d["n"] += 1
        d["ok"] += int(row["ok"])
    for d in by_template.values():
        d["acc"] = d["ok"] / d["n"]

    train_log = Path("/kaggle/working/out/train_log.csv")
    last = ""
    if train_log.exists():
        lines = [ln for ln in train_log.read_text().splitlines() if ln.strip()]
        last = lines[-1] if lines else ""
    metrics = {
        "experiment": "N4-diverse-10m",
        "n": n,
        "accuracy": sum(r["ok"] for r in rows) / n,
        "format_rate": sum(r["format_ok"] for r in rows) / n,
        "by_template": by_template,
        "max_new": MAX_NEW,
        "max_minutes": MAX_MINUTES,
        "step": int(payload.get("step", -1)),
        "tokens": int(payload.get("tokens", -1)),
        "train_log_last": last,
        "smoke_four_templates_accuracy_10_problems": 0.1,
    }
    out = Path("/kaggle/working/diverse10m")
    out.mkdir(parents=True, exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
    (out / "results.json").write_text(json.dumps(rows, indent=2) + "\n")
    print(json.dumps(metrics, indent=2, sort_keys=True), flush=True)

    api = HfApi(token=token)
    api.create_repo(HF_OUT, private=True, exist_ok=True)
    for name in ("metrics.json", "results.json"):
        api.upload_file(path_or_fileobj=str(out / name),
                        path_in_repo=f"evals/{name}", repo_id=HF_OUT)
    if train_log.exists():
        api.upload_file(path_or_fileobj=str(train_log),
                        path_in_repo="logs/train_log.csv", repo_id=HF_OUT)
    print("uploaded diverse-10m metrics", flush=True)


if __name__ == "__main__":
    main()
