"""Kaggle CPU: audit the N4 v2 math/code corpus before GPU training.

Checks token range, EOT structure, document lengths, answer/CoT consistency,
and duplicate rate on the 900M-token train file and the 10M-token val file.
Writes a JSON report to HF. No model, no GPU.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np

HF_REPO = "kalia-lm/kalia-n4-data"
PREFIX = "v4"
TRAIN_NAME = "hard_01.bin"
VAL_NAME = "hard_val.bin"
MANIFEST_NAME = "hard_manifest.json"
AUDIT_NAME = "hard_audit.json"
VOCAB = 50257
EOT = 50256
SAMPLE_DOCS = 20_000


def find_token() -> str:
    token = os.environ.get("HF_TOKEN")
    if token:
        return token
    for p in sorted(Path("/kaggle/input").glob("**/token.txt")):
        if "kalia-hf-token" in str(p):
            return p.read_text().strip()
    raise SystemExit("HF token unavailable")


def audit_split(name: str, path: Path, enc, expected_tokens: int) -> dict:
    toks = np.memmap(path, dtype=np.uint16, mode="r")
    n = int(len(toks))
    print(name, "tokens", n, flush=True)
    eot_pos = np.flatnonzero(toks == EOT)
    n_eot = int(len(eot_pos))
    lengths = np.diff(np.concatenate(([0], eot_pos)))
    if n_eot:
        last_len = n - int(eot_pos[-1]) - 1
        if last_len > 0:
            lengths = np.append(lengths, last_len)
    lengths = lengths[lengths > 0]

    # Sample documents, decode with GPT-2 BPE, and check the final answer.
    sample = []
    if n_eot > 1:
        starts = np.concatenate(([0], eot_pos[:-1] + 1))
        ends = eot_pos
        take = min(SAMPLE_DOCS, len(starts))
        idx = np.linspace(0, len(starts) - 1, take, dtype=np.int64)
        for i in idx:
            ids = toks[int(starts[i]):int(ends[i])].tolist()
            sample.append(enc.decode(ids))

    fmt = ans = eq = eq_ok = 0
    for text in sample:
        has_q = "Q:" in text and "A:" in text
        has_a = "The answer is" in text
        fmt += int(has_q)
        ans += int(has_a)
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
    dup = 0.0 if not sample else 1.0 - len(hashes) / len(sample)

    return {
        "split": name,
        "tokens": n,
        "expected_tokens": expected_tokens,
        "token_count_match": n == expected_tokens,
        "token_min": int(toks.min()),
        "token_max": int(toks.max()),
        "bad_token_count": int(np.count_nonzero(toks >= VOCAB)),
        "eot_count": n_eot,
        "eot_per_1k": n_eot / n * 1000 if n else None,
        "docs": int(len(lengths)),
        "doc_len_mean": float(lengths.mean()) if len(lengths) else None,
        "doc_len_median": float(np.median(lengths)) if len(lengths) else None,
        "doc_len_p95": float(np.percentile(lengths, 95)) if len(lengths) else None,
        "doc_len_max": int(lengths.max()) if len(lengths) else None,
        "sample_docs": len(sample),
        "format_rate": fmt / len(sample) if sample else None,
        "answer_rate": ans / len(sample) if sample else None,
        "equation_checked": eq,
        "equation_consistent_rate": eq_ok / eq if eq else None,
        "duplicate_rate": dup,
    }


def main() -> None:
    token = find_token()
    os.environ["HF_TOKEN"] = token
    from huggingface_hub import HfApi, hf_hub_download

    out = Path("/kaggle/working/audit")
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(hf_hub_download(
        HF_REPO, f"{PREFIX}/{MANIFEST_NAME}", repo_type="dataset",
        token=token, local_dir=str(out))).read_text())
    train = Path(hf_hub_download(
        HF_REPO, f"{PREFIX}/{TRAIN_NAME}", repo_type="dataset",
        token=token, local_dir=str(out)))
    val = Path(hf_hub_download(
        HF_REPO, f"{PREFIX}/{VAL_NAME}", repo_type="dataset",
        token=token, local_dir=str(out)))

    try:
        import tiktoken
    except ImportError:
        import subprocess
        import sys
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tiktoken"],
                       check=True)
        import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    report = {
        "experiment": "N4-data-v4-hard-audit",
        "manifest_train_tokens": manifest.get("train_tokens"),
        "manifest_val_tokens": manifest.get("val_tokens"),
        "train": audit_split("train", train, enc, int(manifest["train_tokens"])),
        "val": audit_split("val", val, enc, int(manifest["val_tokens"])),
    }
    (out / "audit.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)

    api = HfApi(token=token)
    api.upload_file(path_or_fileobj=str(out / "audit.json"),
                    path_in_repo=f"{PREFIX}/{AUDIT_NAME}", repo_id=HF_REPO,
                    repo_type="dataset")
    print(f"uploaded {PREFIX}/{AUDIT_NAME}", flush=True)


if __name__ == "__main__":
    main()
