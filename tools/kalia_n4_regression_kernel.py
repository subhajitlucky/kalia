"""Kaggle regression eval for the N4 1B 150M.

Runs the canonical held-out val and the standard 9-task suite on the N4 run,
then uploads the artifacts to the N4 HF repo. No training, no local compute.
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
HF_REPO = "kalia-lm/kalia-n4-run"
N4_REVISION = "8cb32b475159660e2cf317c1c9ea5965b66a0e71"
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

from tools.analyze_n4_gate import CHECKPOINTS
from tools.kalia_n4_eval_kernel import require_token

read_token = require_token("HF_READ_TOKEN")
write_token = require_token("HF_WRITE_TOKEN")

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download  # noqa: E402

ckpt = hf_hub_download(
    HF_REPO, "checkpoints/ckpt.pt", revision=N4_REVISION, token=read_token,
    local_dir="/kaggle/working/checkpoint",
)
print("checkpoint:", ckpt, flush=True)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


checkpoint_hash = sha256_file(ckpt)
if checkpoint_hash != CHECKPOINTS["n4"]:
    raise SystemExit("Regression checkpoint hash differs from the registered N4 checkpoint")


device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device, "gpus:", torch.cuda.device_count(), flush=True)

val_md = "/kaggle/working/n4_regression_val.md"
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
    "experiment": "N4-1b-regression",
    "checkpoint": {"revision": N4_REVISION, "sha256": checkpoint_hash},
    "val_bin": {"path": val_bin, "sha256": sha256_file(val_bin)},
    "device": device,
    "gpus": torch.cuda.device_count(),
    "tasks": TASKS.split(","),
    "limit": int(LIMIT),
    "val_loss": val,
    "val_md": val_md,
    "bench_json": bench_json,
    "bench_sha256": sha256_file(bench_json),
}
Path("/kaggle/working/eval_manifest.json").write_text(
    json.dumps(manifest, indent=2, sort_keys=True) + "\n"
)
print(json.dumps(manifest, indent=2, sort_keys=True), flush=True)

api = HfApi(token=write_token)
operations = [
    CommitOperationAdd(path_in_repo=remote, path_or_fileobj=local)
    for local, remote in (
        (val_md, "evals/n4_regression_val.md"),
        (bench_json, "evals/bench_9task.json"),
        ("/kaggle/working/eval_manifest.json", "evals/eval_manifest.json"),
    )
]
api.create_commit(repo_id=HF_REPO, operations=operations, commit_message="Publish checkpoint-bound N4 regression")
print("uploaded evals to", HF_REPO, flush=True)
