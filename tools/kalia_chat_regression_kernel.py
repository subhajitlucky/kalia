"""Kaggle regression eval for the X65 150M chat checkpoint.

Runs the canonical held-out val and the standard 9-task suite on the SFT model,
then uploads the artifacts to the chat HF repo. No training, no local compute.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

import torch

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
HF_REPO = "kalia-lm/kalia-chat-150m"
COMMIT = "033c5f8ec34f439559a94ee76720c4b9e75c7e79"
TASKS = "arc_easy,arc_challenge,boolq,hellaswag,lambada_openai,openbookqa,piqa,sciq,winogrande"
LIMIT = "2000"


def sh(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    root = Path("/kaggle/working/kalia")
    if root.exists():
        sh(["rm", "-rf", str(root)])
    sh(["git", "init", str(root)])
    sh(["git", "-C", str(root), "remote", "add", "origin",
        "https://github.com/subhajitlucky/kalia.git"])
    sh(["git", "-C", str(root), "fetch", "--depth", "1", "origin", COMMIT])
    sh(["git", "-C", str(root), "checkout", "FETCH_HEAD"])
    os.chdir(root)
    sys.path.insert(0, str(root))
    for req in ("eval_bench.py", "eval_val.py", "model.py"):
        assert os.path.exists(req), f"{req} missing"

    val_hits = sorted(glob.glob("/kaggle/input/**/val.bin", recursive=True))
    preferred = [p for p in val_hits if "/kalia-prep-v2b/" in p]
    val_hits = preferred or val_hits
    assert val_hits, "attach subhajitlucky/kalia-prep-v2b for val.bin"
    val_bin = val_hits[0]
    print("val:", val_bin, flush=True)

    token = os.environ.get("HF_TOKEN")
    if not token:
        hits = sorted(glob.glob("/kaggle/input/**/token.txt", recursive=True))
        preferred = [p for p in hits if "/kalia-hf-token/" in p]
        if preferred:
            token = Path(preferred[0]).read_text().strip()
    assert token, "add HF_TOKEN or attach kalia-hf-token"

    from huggingface_hub import HfApi, hf_hub_download

    ckpt = hf_hub_download(HF_REPO, "checkpoints/ckpt.pt", token=token,
                           local_dir="/kaggle/working/checkpoint")
    print("checkpoint:", ckpt, flush=True)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("device:", device, "gpus:", torch.cuda.device_count(), flush=True)

    val_md = "/kaggle/working/chat_regression_val.md"
    sh([sys.executable, "eval_val.py",
        "--ckpt", ckpt, "--val-bin", val_bin,
        "--batches", "100", "--batch-size", "8",
        "--device", device, "--out", val_md])

    sh([sys.executable, "-m", "pip", "install", "-q",
        "lm-eval==0.4.9", "transformers<5"])

    bench_json = "/kaggle/working/bench_9task.json"
    sh([sys.executable, "eval_bench.py",
        "--ckpt", ckpt, "--tasks", TASKS,
        "--limit", LIMIT, "--device", device,
        "--out", bench_json])

    text = Path(val_md).read_text()
    m = re.search(r"Val loss:\s*([0-9.]+)", text)
    val = float(m.group(1)) if m else None
    manifest = {
        "experiment": "X65-chat-regression",
        "checkpoint": {"path": ckpt, "sha256": sha256_file(Path(ckpt))},
        "val_bin": {"path": val_bin, "sha256": sha256_file(Path(val_bin))},
        "device": device,
        "gpus": torch.cuda.device_count(),
        "tasks": TASKS.split(","),
        "limit": int(LIMIT),
        "val_loss": val,
    }
    manifest_path = Path("/kaggle/working/chat_regression_manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2, sort_keys=True), flush=True)

    api = HfApi(token=token)
    for local, remote in (
        (val_md, "evals/chat_regression_val.md"),
        (bench_json, "evals/bench_9task.json"),
        (str(manifest_path), "evals/chat_regression_manifest.json"),
    ):
        api.upload_file(path_or_fileobj=local, path_in_repo=remote,
                        repo_id=HF_REPO)
    print("uploaded evals to", HF_REPO, flush=True)


if __name__ == "__main__":
    main()
