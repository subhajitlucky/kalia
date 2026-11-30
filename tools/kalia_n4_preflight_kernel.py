"""Kaggle CPU: pre-flight the 1B N4 pilot before the Dec 5 GPU run.

Reads checkpoint metadata and the v2 data manifest, checks the replay shard,
and computes the expected token/step budget. No model forward, no GPU.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np
import torch

HF_BASE = "kalia-lm/kalia-v150-run"
HF_DATA = "kalia-lm/kalia-n4-data"
BASE_TOKENS = 2_517_106_688
TARGET_TOKENS = 1_000_000_000
MICRO_BATCH = 2
GRAD_ACCUM = 128
CONTEXT = 1024


def find_token() -> str:
    token = os.environ.get("HF_TOKEN")
    if token:
        return token
    for p in sorted(Path("/kaggle/input").glob("**/token.txt")):
        if "kalia-hf-token" in str(p):
            return p.read_text().strip()
    raise SystemExit("HF token unavailable")


def main() -> None:
    token = find_token()
    os.environ["HF_TOKEN"] = token
    from huggingface_hub import HfApi, hf_hub_download

    ckpt = hf_hub_download(HF_BASE, "checkpoints/ckpt.pt", token=token,
                           local_dir="/kaggle/working/base")
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    model_cfg = payload["config"]["model"]
    step = int(payload.get("step", -1))
    tokens = int(payload.get("tokens", -1))

    manifest = json.loads(Path(hf_hub_download(
        HF_DATA, "v2/manifest.json", repo_type="dataset", token=token,
        local_dir="/kaggle/working/data")).read_text())
    train_bin = hf_hub_download(HF_DATA, "v2/train.bin", repo_type="dataset",
                                token=token, local_dir="/kaggle/working/data")
    val_bin = hf_hub_download(HF_DATA, "v2/val.bin", repo_type="dataset",
                              token=token, local_dir="/kaggle/working/data")

    replay_hits = sorted(Path("/kaggle/input").glob(
        "**/kalia-prep-v2b/data/train.bin"))
    assert replay_hits, "kalia-prep-v2b replay shard not attached"
    replay = replay_hits[0]
    replay_tokens = np.memmap(replay, dtype=np.uint16, mode="r")
    first = replay_tokens[:8].tolist()

    gpus = 2
    tokens_per_step = gpus * MICRO_BATCH * GRAD_ACCUM * CONTEXT
    expected_steps = math.ceil(TARGET_TOKENS / tokens_per_step)
    report = {
        "experiment": "N4-1b-preflight",
        "checkpoint": {
            "path": str(ckpt),
            "step": step,
            "tokens": tokens,
            "tokens_match_expected": tokens == BASE_TOKENS,
            "model": model_cfg,
        },
        "v2": {
            "train_tokens": manifest.get("train_tokens"),
            "val_tokens": manifest.get("val_tokens"),
            "train_bytes": Path(train_bin).stat().st_size,
            "val_bytes": Path(val_bin).stat().st_size,
            "train_sha256": manifest.get("train_sha256"),
            "val_sha256": manifest.get("val_sha256"),
        },
        "replay": {
            "path": str(replay),
            "tokens": int(len(replay_tokens)),
            "first_tokens": first,
        },
        "budget": {
            "gpus": gpus,
            "micro_batch": MICRO_BATCH,
            "grad_accum": GRAD_ACCUM,
            "context": CONTEXT,
            "tokens_per_step": tokens_per_step,
            "target_tokens": TARGET_TOKENS,
            "expected_steps": expected_steps,
            "expected_sessions_at_6h": 2,
        },
    }
    report["ready"] = all([
        report["checkpoint"]["tokens_match_expected"],
        report["v2"]["train_tokens"] == 900_000_000,
        report["v2"]["val_tokens"] == 10_000_000,
        report["v2"]["train_bytes"] == 1_800_000_000,
        report["v2"]["val_bytes"] == 20_000_000,
        report["replay"]["tokens"] > 0,
        expected_steps == 1908,
    ])
    out = Path("/kaggle/working/preflight.json")
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)

    api = HfApi(token=token)
    api.upload_file(path_or_fileobj=str(out),
                    path_in_repo="v2/pilot_preflight.json",
                    repo_id=HF_DATA, repo_type="dataset")
    print("uploaded v2/pilot_preflight.json", flush=True)


if __name__ == "__main__":
    main()
