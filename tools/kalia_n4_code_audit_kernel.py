"""Kaggle CPU: audit the 1B code-tracing shard.

Checks token/EOT structure, format/answer consistency, duplicates, and executes
a sample of the Python snippets to verify the printed output matches the gold
answer. No model, no GPU.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import numpy as np

HF_REPO = "kalia-lm/kalia-n4-data"
VOCAB = 50257
EOT = 50256
SAMPLE_DOCS = 20_000
CODE_PREFIX = "Q: What is the output of this Python code?\n"


def find_token() -> str:
    token = os.environ.get("HF_TOKEN")
    if token:
        return token
    for p in sorted(Path("/kaggle/input").glob("**/token.txt")):
        if "kalia-hf-token" in str(p):
            return p.read_text().strip()
    raise SystemExit("HF token unavailable")


def execute_code(text: str):
    if not text.startswith(CODE_PREFIX):
        return None, "no code prefix"
    body = text[len(CODE_PREFIX):].split("\nA:", 1)[0]
    out = []

    def p(*args):
        out.append(" ".join(str(a) for a in args))

    scope = {
        "__builtins__": {},
        "print": p,
        "sum": sum,
        "max": max,
        "min": min,
        "len": len,
        "range": range,
        "sorted": sorted,
    }
    try:
        exec(body, scope, scope)
    except Exception as exc:  # noqa: BLE001 - audit reports the failure
        return None, type(exc).__name__
    if not out:
        return None, "no output"
    try:
        return int(out[0]), None
    except ValueError:
        return None, "non-integer output"


def audit_split(name: str, path: Path, enc, expected_tokens: int) -> dict:
    toks = np.memmap(path, dtype=np.uint16, mode="r")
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
    exec_checked = exec_ok = 0
    exec_fail = {}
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
        printed, err = execute_code(text)
        if printed is None:
            exec_fail[err] = exec_fail.get(err, 0) + 1
        else:
            exec_checked += 1
            exec_ok += int(printed == gold)

    hashes = {hashlib.blake2b(t.encode("utf-8"), digest_size=8).digest()
              for t in sample}
    return {
        "split": name,
        "tokens": n,
        "expected_tokens": expected_tokens,
        "token_count_match": n == expected_tokens,
        "token_min": int(toks.min()),
        "token_max": int(toks.max()),
        "bad_token_count": int(np.count_nonzero(toks >= VOCAB)),
        "eot_count": n_eot,
        "docs": int(len(lengths)),
        "doc_len_mean": float(lengths.mean()) if len(lengths) else None,
        "doc_len_median": float(np.median(lengths)) if len(lengths) else None,
        "sample_docs": len(sample),
        "format_rate": fmt / len(sample) if sample else None,
        "answer_rate": ans / len(sample) if sample else None,
        "equation_checked": eq,
        "equation_consistent_rate": eq_ok / eq if eq else None,
        "duplicate_rate": 0.0 if not sample else 1.0 - len(hashes) / len(sample),
        "code_execution_checked": exec_checked,
        "code_execution_ok": exec_ok,
        "code_execution_rate": exec_ok / exec_checked if exec_checked else None,
        "code_execution_failures": exec_fail,
    }


def main() -> None:
    token = find_token()
    os.environ["HF_TOKEN"] = token
    from huggingface_hub import HfApi, hf_hub_download

    out = Path("/kaggle/working/audit")
    out.mkdir(parents=True, exist_ok=True)
    manifest = json.loads(Path(hf_hub_download(
        HF_REPO, "v5/code_manifest.json", repo_type="dataset",
        token=token, local_dir=str(out))).read_text())
    train = Path(hf_hub_download(
        HF_REPO, "v5/code_01.bin", repo_type="dataset",
        token=token, local_dir=str(out)))
    val = Path(hf_hub_download(
        HF_REPO, "v5/code_val.bin", repo_type="dataset",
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
        "experiment": "N4-data-v5-code-audit",
        "train": audit_split("train", train, enc, int(manifest["train_tokens"])),
        "val": audit_split("val", val, enc, int(manifest["val_tokens"])),
    }
    (out / "code_audit.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)

    api = HfApi(token=token)
    api.upload_file(path_or_fileobj=str(out / "code_audit.json"),
                    path_in_repo="v5/code_audit.json", repo_id=HF_REPO,
                    repo_type="dataset")
    print("uploaded v5/code_audit.json", flush=True)


if __name__ == "__main__":
    main()
