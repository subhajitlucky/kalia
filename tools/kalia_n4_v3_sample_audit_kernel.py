"""Kaggle CPU: sample-audit the nine v3 shards without downloading all 18 GB.

Fetches the first 10M tokens of each shard via an HTTP range request, checks
token range, EOT structure, answer/CoT consistency and duplicate rate, and
uploads a JSON report.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np
import requests

HF_REPO = "kalia-lm/kalia-n4-data"
URL = "https://huggingface.co/datasets/kalia-lm/kalia-n4-data/resolve/main/v3/shard_{:02d}.bin"
PREFIX_BYTES = 20_000_000  # 10M uint16 tokens
VOCAB = 50257
EOT = 50256
SAMPLE_DOCS = 5_000


def find_token() -> str:
    token = os.environ.get("HF_TOKEN")
    if token:
        return token
    for p in sorted(Path("/kaggle/input").glob("**/token.txt")):
        if "kalia-hf-token" in str(p):
            return p.read_text().strip()
    raise SystemExit("HF token unavailable")


def audit_tokens(toks: np.ndarray, enc) -> dict:
    n = int(len(toks))
    eot_pos = np.flatnonzero(toks == EOT)
    n_eot = int(len(eot_pos))
    lengths = np.diff(np.concatenate(([0], eot_pos)))
    if n_eot:
        last = n - int(eot_pos[-1]) - 1
        if last > 0:
            lengths = np.append(lengths, last)
    lengths = lengths[lengths > 0]

    sample = []
    if n_eot > 1:
        starts = np.concatenate(([0], eot_pos[:-1] + 1))
        ends = eot_pos
        take = min(SAMPLE_DOCS, len(starts))
        idx = np.linspace(0, len(starts) - 1, take, dtype=np.int64)
        for i in idx:
            sample.append(enc.decode(
                toks[int(starts[i]):int(ends[i])].tolist()))

    fmt = ans = eq = eq_ok = 0
    for text in sample:
        fmt += int("Q:" in text and "A:" in text)
        ans += int("The answer is" in text)
        m = re.search(r"The answer is\s*(-?\d+)", text)
        if not m:
            continue
        gold = int(m.group(1))
        vals = re.findall(r"=\s*(-?\d+)", text)
        if vals:
            eq += 1
            eq_ok += int(int(vals[-1]) == gold)

    hashes = {hashlib.blake2b(t.encode("utf-8"), digest_size=8).digest()
              for t in sample}
    return {
        "tokens": n,
        "token_min": int(toks.min()),
        "token_max": int(toks.max()),
        "bad_token_count": int(np.count_nonzero(toks >= VOCAB)),
        "eot_count": n_eot,
        "eot_per_1k": n_eot / n * 1000 if n else None,
        "docs": int(len(lengths)),
        "doc_len_mean": float(lengths.mean()) if len(lengths) else None,
        "doc_len_median": float(np.median(lengths)) if len(lengths) else None,
        "sample_docs": len(sample),
        "format_rate": fmt / len(sample) if sample else None,
        "answer_rate": ans / len(sample) if sample else None,
        "equation_checked": eq,
        "equation_consistent_rate": eq_ok / eq if eq else None,
        "duplicate_rate": 0.0 if not sample else 1.0 - len(hashes) / len(sample),
    }


def main() -> None:
    token = find_token()
    os.environ["HF_TOKEN"] = token
    try:
        import tiktoken
    except ImportError:
        import subprocess
        import sys
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tiktoken"],
                       check=True)
        import tiktoken
    enc = tiktoken.get_encoding("gpt2")

    report = {}
    for i in range(1, 10):
        url = URL.format(i)
        headers = {
            "Authorization": f"Bearer {token}",
            "Range": f"bytes=0-{PREFIX_BYTES - 1}",
        }
        r = requests.get(url, headers=headers, stream=True, timeout=180)
        r.raise_for_status()
        data = r.raw.read(PREFIX_BYTES)
        r.close()
        toks = np.frombuffer(data, dtype=np.uint16)
        print("shard", i, "bytes", len(data), "tokens", len(toks), flush=True)
        report[f"shard_{i:02d}"] = audit_tokens(toks, enc)
        print(json.dumps(report[f"shard_{i:02d}"], sort_keys=True), flush=True)

    out = Path("/kaggle/working/v3_sample_audit.json")
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    from huggingface_hub import HfApi
    api = HfApi(token=token)
    api.upload_file(path_or_fileobj=str(out),
                    path_in_repo="v3/sample_audit.json",
                    repo_id=HF_REPO, repo_type="dataset")
    print("uploaded v3/sample_audit.json", flush=True)


if __name__ == "__main__":
    main()
