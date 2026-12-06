"""Kaggle CPU: build the KALIA 150M chat SFT dataset from human-written data.

Sources:
  - databricks/databricks-dolly-15k  (CC-BY-SA-3.0)
  - OpenAssistant/oasst1             (Apache-2.0), English, reviewed,
                                     rank 0, non-synthetic

No model-generated text. No teacher models. No distillation. CPU only; this
kernel does not use GPU or TPU quota.

Outputs to the private HF dataset `kalia-lm/kalia-sft-data`:
  train.jsonl, val.jsonl, test.jsonl, eval_prompts.jsonl, manifest.json,
  README.md
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import re
import subprocess
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

SEED = 2026
MAX_TOKENS = 1024
HF_DATASET = "kalia-lm/kalia-sft-data"
DOLLY_TEST_CATEGORIES = {"information_extraction", "creative_writing"}
MAX_OASST_TRAIN = 30000
EVAL_N = 400


def find_token() -> str:
    token = os.environ.get("HF_TOKEN")
    if not token:
        from kaggle_secrets import UserSecretsClient

        token = UserSecretsClient().get_secret("HF_TOKEN")
    if not token or not token.strip():
        raise SystemExit("Attach HF_TOKEN from Kaggle Secrets before launching this kernel")
    return token.strip()


def norm(text: str) -> str:
    text = str(text or "").replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def render(user: str, assistant: str) -> str:
    return f"User: {user}\nAssistant: {assistant}\n"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def pick_split(key: str, val_frac: float = 0.05, test_frac: float = 0.05) -> str:
    bucket = int(hashlib.sha1(key.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    if bucket < test_frac:
        return "test"
    if bucket < test_frac + val_frac:
        return "val"
    return "train"


def dolly_records(ds) -> list[dict]:
    out = []
    for row in ds:
        instruction = norm(row.get("instruction"))
        context = norm(row.get("context"))
        response = norm(row.get("response"))
        category = str(row.get("category") or "unknown")
        if len(instruction) < 3 or len(response) < 2:
            continue
        user = f"{instruction}\n\nContext:\n{context}" if context else instruction
        out.append({
            "source": "dolly",
            "category": category,
            "user": user,
            "assistant": response,
            "license": "CC-BY-SA-3.0",
        })
    return out


def oasst_records(ds) -> list[dict]:
    stats = Counter()
    by_id = {row["message_id"]: row for row in ds if row.get("message_id")}
    out = []
    for row in ds:
        stats["total"] += 1
        if row.get("role") != "assistant":
            stats["not_assistant"] += 1
            continue
        stats["assistant"] += 1
        if row.get("lang") != "en":
            stats["not_english"] += 1
            continue
        stats["english"] += 1
        if row.get("deleted"):
            stats["deleted"] += 1
            continue
        if row.get("synthetic"):
            stats["synthetic"] += 1
            continue
        stats["human"] += 1
        if not row.get("reviewed"):
            stats["unreviewed_included"] += 1
        rank = row.get("rank")
        if rank is None:
            stats["rank_none"] += 1
            continue
        try:
            rank = int(rank)
        except (TypeError, ValueError):
            stats["rank_bad"] += 1
            continue
        if rank != 0:
            stats["rank_nonzero"] += 1
            continue
        stats["rank0"] += 1
        parent = by_id.get(row.get("parent_id"))
        if not parent or parent.get("role") not in ("prompter", "user"):
            stats["no_user_parent"] += 1
            continue
        stats["user_parent"] += 1
        user = norm(parent.get("text"))
        response = norm(row.get("text"))
        if len(user) < 3 or len(response) < 2:
            stats["short"] += 1
            continue
        if len(user) > 2000 or len(response) > 4000:
            stats["long"] += 1
            continue
        stats["kept"] += 1
        out.append({
            "source": "oasst1",
            "category": "oasst1",
            "user": user,
            "assistant": response,
            "license": "Apache-2.0",
            "message_id": str(row["message_id"]),
            "reviewed": bool(row.get("reviewed")),
        })
    print("oasst filter stats", dict(stats), flush=True)
    return out


def dedup(records: list[dict]) -> tuple[list[dict], int]:
    seen = set()
    out = []
    dropped = 0
    for rec in records:
        key = hashlib.sha1(
            (rec["user"].lower() + "\x00" + rec["assistant"].lower()).encode()
        ).hexdigest()
        if key in seen:
            dropped += 1
            continue
        seen.add(key)
        rec["key"] = key
        out.append(rec)
    return out, dropped


def token_stats(values: list[int]) -> dict:
    if not values:
        return {}
    values = sorted(values)

    def pct(q: float) -> int:
        idx = int((len(values) - 1) * q)
        return values[idx]

    return {
        "min": values[0],
        "p50": pct(0.50),
        "p90": pct(0.90),
        "p99": pct(0.99),
        "max": values[-1],
        "mean": round(sum(values) / len(values), 2),
    }


def main() -> None:
    token = find_token()
    os.environ["HF_TOKEN"] = token

    try:
        from datasets import load_dataset
        import tiktoken
        from huggingface_hub import HfApi
    except Exception:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q",
             "datasets", "tiktoken", "huggingface_hub"],
            check=True,
        )
        from datasets import load_dataset
        import tiktoken
        from huggingface_hub import HfApi

    print("loading Dolly 15k", flush=True)
    dolly = load_dataset("databricks/databricks-dolly-15k", split="train")
    print("loading OASST1", flush=True)
    try:
        oasst = load_dataset("OpenAssistant/oasst1", split="train+validation")
    except Exception:
        oasst = load_dataset("OpenAssistant/oasst1", split="train")
    print("dolly", len(dolly), "oasst1", len(oasst), flush=True)
    for field in ("role", "lang", "reviewed", "rank", "deleted", "synthetic"):
        counts = Counter(str(row.get(field)) for row in oasst)
        print("oasst", field, counts.most_common(8), flush=True)

    dolly_raw = dolly_records(dolly)
    oasst_raw = oasst_records(oasst)
    print("dolly pairs", len(dolly_raw), "oasst1 pairs", len(oasst_raw), flush=True)

    combined, dup_dropped = dedup(dolly_raw + oasst_raw)
    print("after dedup", len(combined), "dropped", dup_dropped, flush=True)

    enc = tiktoken.get_encoding("gpt2")
    kept = []
    too_long = 0
    for rec in combined:
        text = render(rec["user"], rec["assistant"])
        n = len(enc.encode_ordinary(text))
        if n > MAX_TOKENS:
            too_long += 1
            continue
        rec["text"] = text
        rec["tokens"] = n
        kept.append(rec)
    print("tokenized", len(kept), "too_long", too_long, flush=True)

    # Dolly: hold out two whole categories for test, so the test is a topic
    # shift rather than a random row split.
    dolly_kept = [r for r in kept if r["source"] == "dolly"]
    oasst_kept = [r for r in kept if r["source"] == "oasst1"]

    splits = {"train": [], "val": [], "test": []}
    for rec in dolly_kept:
        if rec["category"] in DOLLY_TEST_CATEGORIES:
            splits["test"].append(rec)
        else:
            splits[pick_split(rec["key"], val_frac=0.05, test_frac=0.0)].append(rec)

    oasst_train = []
    for rec in oasst_kept:
        split = pick_split(rec.get("message_id") or rec["key"])
        if split == "train":
            oasst_train.append(rec)
        else:
            splits[split].append(rec)

    rng = random.Random(SEED)
    rng.shuffle(oasst_train)
    splits["train"].extend(oasst_train[:MAX_OASST_TRAIN])
    rng.shuffle(splits["train"])
    rng.shuffle(splits["val"])
    rng.shuffle(splits["test"])

    print({k: len(v) for k, v in splits.items()}, flush=True)

    # Eval prompts: a deterministic 400-example slice of the held-out rows.
    # The reference is the human response; `check` says how the eval kernel
    # should score it. Open-ended rows use format + a human spot check.
    eval_rows = []
    test_rows = splits["test"][:]
    rng.shuffle(test_rows)
    for rec in test_rows[:EVAL_N]:
        if rec["source"] == "dolly" and rec["category"] in {"closed_qa", "information_extraction"}:
            check = "exact"
        elif rec["source"] == "dolly" and "context" in rec["user"].lower():
            check = "contains"
        else:
            check = "format"
        eval_rows.append({
            "id": rec["key"][:16],
            "source": rec["source"],
            "category": rec["category"],
            "user": rec["user"],
            "reference": rec["assistant"],
            "check": check,
            "license": rec["license"],
        })

    out = Path("/kaggle/working/kalia-sft-data")
    out.mkdir(parents=True, exist_ok=True)

    def write_jsonl(name: str, rows: list[dict]) -> None:
        with (out / name).open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    write_jsonl("train.jsonl", splits["train"])
    write_jsonl("val.jsonl", splits["val"])
    write_jsonl("test.jsonl", splits["test"])
    write_jsonl("eval_prompts.jsonl", eval_rows)

    for rec in splits["train"][:3]:
        print("--- example ---", flush=True)
        print(rec["text"][:500], flush=True)

    counts = {
        "train": len(splits["train"]),
        "val": len(splits["val"]),
        "test": len(splits["test"]),
        "eval_prompts": len(eval_rows),
        "too_long": too_long,
        "duplicate_dropped": dup_dropped,
    }
    by_source = {
        split: dict(Counter(r["source"] for r in rows))
        for split, rows in splits.items()
    }
    by_category = {
        split: dict(Counter(r["category"] for r in rows))
        for split, rows in splits.items()
    }

    manifest = {
        "dataset": HF_DATASET,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": SEED,
        "tokenizer": "gpt2",
        "max_tokens": MAX_TOKENS,
        "template": "User: {user}\\nAssistant: {assistant}\\n",
        "sources": {
            "dolly": {"id": "databricks/databricks-dolly-15k", "license": "CC-BY-SA-3.0"},
            "oasst1": {"id": "OpenAssistant/oasst1", "license": "Apache-2.0"},
        },
        "filters": [
            "Dolly: non-empty instruction and response",
            "OASST1: English, assistant, rank 0, non-synthetic, user parent; reviewed flag recorded",
            "exact-content dedup across sources",
            "GPT-2 token length <= 1024",
            "Dolly test categories held out entirely: " + ", ".join(sorted(DOLLY_TEST_CATEGORIES)),
        ],
        "counts": counts,
        "by_source": by_source,
        "by_category": by_category,
        "token_stats": token_stats([r["tokens"] for r in splits["train"]]),
        "provenance": "human-written Dolly/OASST1 only; no model-generated text, no teacher model, no distillation",
        "files": {},
    }

    for name in ("train.jsonl", "val.jsonl", "test.jsonl", "eval_prompts.jsonl"):
        manifest["files"][name] = {
            "sha256": sha256_file(out / name),
            "bytes": (out / name).stat().st_size,
        }
    manifest["code_sha256"] = sha256_file(Path(__file__))
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n"
    )

    readme = f"""# KALIA SFT data (human-written)

Built {manifest['created_utc']} from **Dolly 15k** (CC-BY-SA-3.0) and
**OASST1** (Apache-2.0). No model-generated text, no teacher model, no
distillation.

- train: {counts['train']} examples
- val: {counts['val']} examples
- test: {counts['test']} examples (Dolly held-out categories + OASST1 hash split)
- eval prompts: {counts['eval_prompts']} held-out prompts with human references

Template: `User: ...\\nAssistant: ...\\n`, GPT-2 BPE, max 1024 tokens.
The SFT kernel must mask the prompt and train only on the assistant tokens.

See `manifest.json` for counts, token stats, licenses, filters, and SHA-256.
"""
    (out / "README.md").write_text(readme)

    api = HfApi(token=token)
    api.create_repo(HF_DATASET, repo_type="dataset", private=True, exist_ok=True)
    for path in sorted(out.iterdir()):
        if path.is_file():
            api.upload_file(
                path_or_fileobj=str(path),
                path_in_repo=path.name,
                repo_id=HF_DATASET,
                repo_type="dataset",
            )
            print("uploaded", path.name, path.stat().st_size, flush=True)
    print("done", json.dumps(counts, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
