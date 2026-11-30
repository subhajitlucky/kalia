"""Kaggle eval kernel for the finished X64 150M.

Runs on Kaggle GPU (or CPU if the GPU queue is empty). No training, no local
laptop compute. Downloads the final checkpoint from HF, runs the high-precision
held-out val and the standard 9-task suite, uploads the artifacts back to HF.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
HF_REPO = "kalia-lm/kalia-v150-run"
TASKS = "arc_easy,arc_challenge,boolq,hellaswag,lambada_openai,openbookqa,piqa,sciq,winogrande"
LIMIT = "2000"

hits = sorted(glob.glob("/kaggle/input/**/train.py", recursive=True))
preferred = [p for p in hits if "/kalia-code-dev/" in p]
assert preferred, f"kalia-code-dev not attached: {hits}"
code_root = os.path.dirname(preferred[0])
work = "/kaggle/working/kalia"
if not os.path.exists(work):
    shutil.copytree(code_root, work)
os.chdir(work)
sys.path.insert(0, work)
for req in ("eval_bench.py", "eval_val.py", "model.py"):
    assert os.path.exists(req), f"{req} missing"
print("code:", code_root, flush=True)

train_hits = sorted(glob.glob("/kaggle/input/**/val.bin", recursive=True))
preferred_val = [p for p in train_hits if "/kalia-prep-v2b/" in p]
train_hits = preferred_val or train_hits
assert train_hits, "attach subhajitlucky/kalia-prep-v2b for val.bin"
val_bin = train_hits[0]
print("val:", val_bin, flush=True)

HF_TOKEN = os.environ.get("HF_TOKEN")
if not HF_TOKEN:
    try:
        from kaggle_secrets import UserSecretsClient
        HF_TOKEN = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception as exc:
        print("HF secret unavailable:", exc, flush=True)
if not HF_TOKEN:
    token_hits = sorted(glob.glob("/kaggle/input/**/token.txt", recursive=True))
    preferred_token = [p for p in token_hits if "/kalia-hf-token/" in p]
    if preferred_token:
        HF_TOKEN = Path(preferred_token[0]).read_text().strip()
        print("HF token loaded from private Kaggle dataset", flush=True)
assert HF_TOKEN, "add HF_TOKEN or attach kalia-hf-token"

from huggingface_hub import HfApi, hf_hub_download  # noqa: E402

ckpt = hf_hub_download(
    HF_REPO, "checkpoints/ckpt.pt", token=HF_TOKEN,
    local_dir="/kaggle/working/checkpoint",
)
print("checkpoint:", ckpt, flush=True)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device, "gpus:", torch.cuda.device_count(), flush=True)

val_md = "/kaggle/working/final_val.md"
subprocess.run([
    sys.executable, "eval_val.py",
    "--ckpt", ckpt, "--val-bin", val_bin,
    "--batches", "100", "--batch-size", "8",
    "--device", device, "--out", val_md,
], check=True)

subprocess.run([
    sys.executable, "-m", "pip", "install", "-q",
    "lm-eval==0.4.9", "transformers<5",
], check=True)

bench_json = "/kaggle/working/bench_9task.json"
subprocess.run([
    sys.executable, "eval_bench.py",
    "--ckpt", ckpt, "--tasks", TASKS,
    "--limit", LIMIT, "--device", device,
    "--out", bench_json,
], check=True)

text = Path(val_md).read_text()
import re
m = re.search(r"Val loss:\s*([0-9.]+)", text)
val = float(m.group(1)) if m else None
manifest = {
    "experiment": "X64-v150-eval",
    "checkpoint": {"path": ckpt, "sha256": sha256_file(ckpt)},
    "val_bin": {"path": val_bin, "sha256": sha256_file(val_bin)},
    "device": device,
    "gpus": torch.cuda.device_count(),
    "tasks": TASKS.split(","),
    "limit": int(LIMIT),
    "val_loss": val,
    "val_md": val_md,
    "bench_json": bench_json,
}
Path("/kaggle/working/eval_manifest.json").write_text(
    json.dumps(manifest, indent=2, sort_keys=True) + "\n"
)
print(json.dumps(manifest, indent=2, sort_keys=True), flush=True)

api = HfApi(token=HF_TOKEN)
for local, remote in (
    (val_md, "evals/final_val.md"),
    (bench_json, "evals/bench_9task.json"),
    ("/kaggle/working/eval_manifest.json", "evals/eval_manifest.json"),
):
    api.upload_file(path_or_fileobj=local, path_in_repo=remote, repo_id=HF_REPO)
print("uploaded evals to", HF_REPO, flush=True)
