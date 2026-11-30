"""Kaggle CPU: pre-flight the 10B N4 continuation.

Verifies the v2/v3/v4 shard inventory and replay shard without downloading the
18 GB corpus, then writes the 10-session budget table. No model, no GPU.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np

HF_DATA = "kalia-lm/kalia-n4-data"
BASE_TOKENS = 2_517_106_688
PILOT_TOKENS = 1_000_000_000
SHARD_TOKENS = 1_000_000_000
BASIC_SHARDS = 8
TARGET_TOKENS = 10_000_000_000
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
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    info = api.dataset_info(HF_DATA, files_metadata=True)
    sizes = {s.rfilename: s.size for s in info.siblings}

    required = {
        "v2/train.bin": 1_800_000_000,
        "v2/val.bin": 20_000_000,
        "v2/eval_problems.json": None,
        "v4/hard_01.bin": 2_000_000_000,
        "v4/hard_val.bin": 20_000_000,
        "v4/hard_eval.json": None,
    }
    for i in range(1, BASIC_SHARDS + 1):
        required[f"v3/shard_{i:02d}.bin"] = 2_000_000_000
    missing = [k for k in required if k not in sizes]
    wrong = [k for k, v in required.items()
             if v is not None and sizes.get(k) != v]

    replay_hits = sorted(Path("/kaggle/input").glob(
        "**/kalia-prep-v2b/data/train.bin"))
    assert replay_hits, "kalia-prep-v2b replay shard not attached"
    replay = replay_hits[0]
    replay_tokens = np.memmap(replay, dtype=np.uint16, mode="r")
    replay_n = int(len(replay_tokens))

    gpus = 2
    tokens_per_step = gpus * MICRO_BATCH * GRAD_ACCUM * CONTEXT
    steps_per_session = math.ceil(1_000_000_000 / tokens_per_step)
    sessions = []
    for i in range(10):
        if i == 0:
            data = "v2/train.bin"
            label = "pilot-basic"
        elif i <= BASIC_SHARDS:
            data = f"v3/shard_{i:02d}.bin"
            label = "basic"
        else:
            data = "v4/hard_01.bin"
            label = "hard"
        sessions.append({
            "session": i + 1,
            "data": data,
            "label": label,
            "math_tokens": 900_000_000,
            "replay_tokens": 100_000_000,
            "total_tokens": 1_000_000_000,
            "steps": steps_per_session,
        })

    report = {
        "experiment": "N4-10b-preflight",
        "target_tokens": TARGET_TOKENS,
        "math_tokens": 9_000_000_000,
        "replay_tokens": 1_000_000_000,
        "sessions": sessions,
        "steps_per_session": steps_per_session,
        "total_steps": steps_per_session * 10,
        "inventory": {
            "missing": missing,
            "wrong_size": wrong,
            "v3_shard_09_reserved": "v3/shard_09.bin" in sizes,
            "hard_shard_present": "v4/hard_01.bin" in sizes,
        },
        "replay": {
            "path": str(replay),
            "tokens": replay_n,
            "expected_tokens": 2_400_000_000,
        },
    }
    report["ready"] = (
        not missing and not wrong
        and replay_n == 2_400_000_000
        and "v4/hard_01.bin" in sizes
    )
    out = Path("/kaggle/working/tenb_preflight.json")
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)

    api.upload_file(path_or_fileobj=str(out),
                    path_in_repo="v3/tenb_preflight.json",
                    repo_id=HF_DATA, repo_type="dataset")
    print("uploaded v3/tenb_preflight.json", flush=True)


if __name__ == "__main__":
    main()
