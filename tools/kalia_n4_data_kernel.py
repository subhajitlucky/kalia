"""Kaggle CPU: build the N4 in-model math corpus.

Procedural arithmetic word problems with chain-of-thought, four training
templates and two held-out templates. Tokenized with GPT-2 BPE, written as
uint16 shards and uploaded to HF. No teacher model, no distillation.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path

import numpy as np

HF_REPO = "kalia-lm/kalia-n4-data"
TRAIN_TOKENS = 10_000_000
VAL_TOKENS = 1_000_000

NAMES = ["Alice", "Bob", "Chen", "Dara", "Eli", "Fatima", "Gita", "Hugo",
         "Iris", "Jae", "Kiran", "Lena", "Milo", "Nadia", "Omar", "Priya"]

TRAIN_TEMPLATES = [
    ("add", lambda a, b, c: a + b,
     "Q: {name} has {a} apples. {name} buys {b} more. How many apples does {name} have now?\n"
     "A: Let's solve step by step.\n"
     "{name} starts with {a} apples.\n"
     "{name} buys {b} more.\n"
     "{a} + {b} = {ans}.\n"
     "The answer is {ans}.\n"),
    ("sub", lambda a, b, c: a - b,
     "Q: {name} has {a} pencils. {name} gives away {b}. How many pencils does {name} have left?\n"
     "A: Let's solve step by step.\n"
     "{name} starts with {a} pencils.\n"
     "{name} gives away {b}.\n"
     "{a} - {b} = {ans}.\n"
     "The answer is {ans}.\n"),
    ("mul", lambda a, b, c: a * b,
     "Q: {name} has {a} boxes with {b} marbles in each. How many marbles are there in total?\n"
     "A: Let's solve step by step.\n"
     "There are {a} boxes, each with {b} marbles.\n"
     "{a} * {b} = {ans}.\n"
     "The answer is {ans}.\n"),
    ("div", lambda a, b, c: a // b,
     "Q: {name} has {a} candies and divides them equally among {b} friends. How many does each friend get?\n"
     "A: Let's solve step by step.\n"
     "There are {a} candies shared by {b} friends.\n"
     "{a} // {b} = {ans}.\n"
     "The answer is {ans}.\n"),
]

EVAL_TEMPLATES = [
    ("two_step", lambda a, b, c: a + b - c,
     "Q: {name} has {a} stickers, buys {b} more, then gives away {c}. How many stickers does {name} have left?\n"
     "A: Let's solve step by step.\n"
     "{name} starts with {a} stickers.\n"
     "{name} buys {b} more: {a} + {b} = {ab}.\n"
     "{name} gives away {c}: {ab} - {c} = {ans}.\n"
     "The answer is {ans}.\n"),
    ("compare", lambda a, b, c: a - b,
     "Q: {name} has {a} coins and {other} has {b}. How many more coins does {name} have?\n"
     "A: Let's solve step by step.\n"
     "{name} has {a} coins.\n"
     "{other} has {b} coins.\n"
     "{a} - {b} = {ans}.\n"
     "The answer is {ans}.\n"),
]


def make_example(rng, templ):
    name = rng.choice(NAMES)
    other = rng.choice([x for x in NAMES if x != name])
    if "candies" in templ:
        b = rng.randint(2, 9)
        ans = rng.randint(2, 12)
        a = b * ans
        c = 0
    elif "boxes" in templ:
        a, b, c = rng.randint(2, 12), rng.randint(2, 12), 0
    elif "gives away" in templ and "buys" not in templ:
        a = rng.randint(10, 80)
        b = rng.randint(1, a - 1)
        c = 0
    elif "buys" in templ and "gives away" in templ:
        a = rng.randint(10, 60)
        b = rng.randint(2, 30)
        c = rng.randint(1, a + b)
    elif "How many more coins" in templ:
        a = rng.randint(10, 90)
        b = rng.randint(1, a - 1)
        c = 0
    else:
        a, b, c = rng.randint(2, 60), rng.randint(2, 60), 0
    return name, other, a, b, c


def build(tokens_target, templates, seed):
    try:
        import tiktoken
    except ImportError:
        import subprocess, sys
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tiktoken"], check=True)
        import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    rng = random.Random(seed)
    toks = []
    n = 0
    while len(toks) < tokens_target:
        label = rng.choice(templates)
        name, other, a, b, c = make_example(rng, label[2])
        ans = label[1](a, b, c)
        text = label[2].format(name=name, other=other, a=a, b=b, c=c,
                               ans=ans, ab=a + b)
        ids = enc.encode_ordinary(text) + [50256]
        toks.extend(ids)
        n += 1
    return np.array(toks[:tokens_target], dtype=np.uint16), n


def main() -> None:
    HF_TOKEN = os.environ.get("HF_TOKEN")
    if not HF_TOKEN:
        for p in sorted(Path("/kaggle/input").glob("**/token.txt")):
            if "kalia-hf-token" in str(p):
                HF_TOKEN = p.read_text().strip(); break
    assert HF_TOKEN, "HF token unavailable"
    from huggingface_hub import HfApi

    out = Path("/kaggle/working/n4data"); out.mkdir(parents=True, exist_ok=True)
    print("building train", flush=True)
    train, n_train = build(TRAIN_TOKENS, TRAIN_TEMPLATES, 2026)
    print("building val", flush=True)
    val, n_val = build(VAL_TOKENS, EVAL_TEMPLATES, 2027)
    (out / "train.bin").write_bytes(train.tobytes())
    (out / "val.bin").write_bytes(val.tobytes())
    manifest = {
        "experiment": "N4-data-smoke",
        "train_tokens": int(train.size),
        "val_tokens": int(val.size),
        "train_examples": n_train,
        "val_examples": n_val,
        "train_templates": [t[0] for t in TRAIN_TEMPLATES],
        "val_templates": [t[0] for t in EVAL_TEMPLATES],
        "tokenizer": "gpt2",
        "train_sha256": hashlib.sha256(train.tobytes()).hexdigest(),
        "val_sha256": hashlib.sha256(val.tobytes()).hexdigest(),
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2, sort_keys=True), flush=True)

    api = HfApi(token=HF_TOKEN)
    api.create_repo(HF_REPO, repo_type="dataset", private=True, exist_ok=True)
    for name in ("train.bin", "val.bin", "manifest.json"):
        api.upload_file(path_or_fileobj=str(out / name),
                        path_in_repo=f"smoke/{name}", repo_id=HF_REPO,
                        repo_type="dataset")
    print("uploaded to", HF_REPO, flush=True)


if __name__ == "__main__":
    main()
