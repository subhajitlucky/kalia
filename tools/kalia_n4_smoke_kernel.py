"""Kaggle GPU: N4 in-model math smoke (10M tokens).

Loads the final 150M, continues pretraining on procedural arithmetic
chain-of-thought data (four templates), and evaluates on two held-out templates.
No tools, no calculator, no base change in the checkpoint beyond this run.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import torch

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
HF_REPO = "kalia-lm/kalia-v150-run"
N4_REPO = "kalia-lm/kalia-n4-data"
MAX_MINUTES = 25

hits = sorted(glob.glob("/kaggle/input/**/train.py", recursive=True))
preferred = [p for p in hits if "/kalia-code-dev/" in p]
assert preferred, f"kalia-code-dev not attached: {hits}"
code_root = os.path.dirname(preferred[0])
work = "/kaggle/working/kalia"
if not os.path.exists(work):
    shutil.copytree(code_root, work)
os.chdir(work)
sys.path.insert(0, work)
for req in ("train.py", "model.py", "optim.py", "data.py", "eval_val.py"):
    assert os.path.exists(req), f"{req} missing"

HF_TOKEN = os.environ.get("HF_TOKEN")
if not HF_TOKEN:
    for p in sorted(glob.glob("/kaggle/input/**/token.txt", recursive=True)):
        if "kalia-hf-token" in p:
            HF_TOKEN = Path(p).read_text().strip(); break
assert HF_TOKEN, "HF token unavailable"
from huggingface_hub import HfApi, hf_hub_download

data_dir = Path("/kaggle/working/n4data"); data_dir.mkdir(parents=True, exist_ok=True)
for name in ("train.bin", "val.bin"):
    hf_hub_download(N4_REPO, f"smoke/{name}", repo_type="dataset",
                    token=HF_TOKEN, local_dir=str(data_dir))
    src = data_dir / "smoke" / name
    if src.exists():
        shutil.move(str(src), str(data_dir / name))
print("data", list(data_dir.iterdir()), flush=True)

ckpt = hf_hub_download(HF_REPO, "checkpoints/ckpt.pt", token=HF_TOKEN,
                       local_dir="/kaggle/working/base")
print("base", ckpt, flush=True)

config = Path("/kaggle/working/kalia-n4-smoke.yaml")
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
  eval_interval: 100
  eval_steps: 20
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
       "--resume-from", ckpt,
       "--max-minutes", str(MAX_MINUTES)]
if torch.cuda.device_count() >= 2:
    cmd = [sys.executable, "-m", "torch.distributed.run",
           "--nproc_per_node", str(torch.cuda.device_count())] + cmd[1:]
print("running:", cmd, flush=True)
subprocess.run(cmd, check=True)

val_md = "/kaggle/working/n4_val.md"
subprocess.run([sys.executable, "eval_val.py",
                "--ckpt", "/kaggle/working/out/ckpt.pt",
                "--val-bin", str(data_dir / "val.bin"),
                "--batches", "20", "--batch-size", "8",
                "--device", "cuda", "--out", val_md], check=True)
text = Path(val_md).read_text()
m = re.search(r"Val loss:\s*([0-9.]+)", text)
val = float(m.group(1)) if m else None
ck = torch.load("/kaggle/working/out/ckpt.pt", map_location="cpu", weights_only=False)
manifest = {
    "experiment": "N4-smoke",
    "base": ckpt,
    "train_tokens": 10_000_000,
    "val_tokens": 1_000_000,
    "steps": int(ck.get("step", -1)),
    "tokens_seen": int(ck.get("tokens", -1)),
    "val_loss": val,
    "max_minutes": MAX_MINUTES,
}
Path("/kaggle/working/n4_manifest.json").write_text(
    json.dumps(manifest, indent=2, sort_keys=True) + "\n")
print(json.dumps(manifest, indent=2, sort_keys=True), flush=True)

api = HfApi(token=HF_TOKEN)
for local, remote in ((val_md, "evals/N4_smoke_val.md"),
                      ("/kaggle/working/n4_manifest.json", "evals/N4_smoke_manifest.json")):
    api.upload_file(path_or_fileobj=local, path_in_repo=remote, repo_id=HF_REPO)
print("uploaded N4 smoke artifacts", flush=True)
