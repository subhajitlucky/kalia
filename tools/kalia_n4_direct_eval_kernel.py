"""Kaggle N4 smoke direct eval: in-model math, no tools.

Loads the N4 smoke checkpoint from the training kernel output and generates a
chain-of-thought answer for 80 held-out problems (two unseen templates).
Exact-match is parsed from "The answer is X". CPU/GPU only; no laptop.
"""

from __future__ import annotations

import glob
import json
import os
import random
import re
import shutil
import sys
from pathlib import Path

import torch

HF_REPO = "kalia-lm/kalia-v150-run"
N_EVAL_PER_TEMPLATE = 40
MAX_NEW = 96

TEMPLATES = [
    ("{name} has {a} stickers, buys {b} more, then gives away {c}. How many stickers does {name} have left?",
     lambda a, b, c: a + b - c),
    ("{name} has {a} coins and {other} has {b}. How many more coins does {name} have?",
     lambda a, b, c: a - b),
]
NAMES = ["Alice", "Bob", "Chen", "Dara", "Eli", "Fatima", "Gita", "Hugo"]


def make_eval(seed=2026):
    rng = random.Random(seed)
    out = []
    for templ, fn in TEMPLATES:
        for _ in range(N_EVAL_PER_TEMPLATE):
            name = rng.choice(NAMES)
            other = rng.choice([x for x in NAMES if x != name])
            if "more coins" in templ:
                a = rng.randint(10, 90); b = rng.randint(1, a - 1); c = 0
            else:
                a = rng.randint(10, 80); b = rng.randint(2, 30); c = rng.randint(1, a + b)
            q = templ.format(name=name, other=other, a=a, b=b, c=c)
            out.append((q, int(fn(a, b, c))))
    rng.shuffle(out)
    return out


def main() -> None:
    hits = sorted(glob.glob("/kaggle/input/**/model.py", recursive=True))
    preferred = [p for p in hits if "/kalia-code-dev/" in p]
    assert preferred, f"kalia-code-dev not attached: {hits}"
    code_root = os.path.dirname(preferred[0])
    work = "/kaggle/working/kalia"
    if not os.path.exists(work):
        shutil.copytree(code_root, work)
    os.chdir(work)
    sys.path.insert(0, work)
    from model import GPT, GPTConfig

    ck_hits = sorted(glob.glob("/kaggle/input/**/out/ckpt.pt", recursive=True))
    preferred_ck = [p for p in ck_hits if "kalia-n4-smoke" in p]
    ck_hits = preferred_ck or ck_hits
    assert ck_hits, f"N4 smoke checkpoint not attached: {ck_hits}"
    ckpt = ck_hits[0]
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = GPTConfig(**payload["config"]["model"])
    model = GPT(cfg)
    model.load_state_dict(payload["model"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).float().eval()
    print("checkpoint", ckpt, "device", device, flush=True)

    import tiktoken
    enc = tiktoken.get_encoding("gpt2")

    def generate(prompt: str) -> str:
        ids = torch.tensor([enc.encode_ordinary(prompt)], dtype=torch.long, device=device)
        with torch.inference_mode():
            generated = []
            for _ in range(MAX_NEW):
                logits, _ = model(ids[:, -model.cfg.context_len:])
                token = int(logits[0, -1].argmax())
                if token == enc.eot_token:
                    break
                generated.append(token)
                ids = torch.cat((ids, torch.tensor([[token]], device=device)), dim=1)
        return enc.decode(generated)

    rows = []
    for q, gold in make_eval():
        text = generate(f"Q: {q}\nA:")
        m = re.search(r"The answer is\s*(-?\d+)", text)
        pred = int(m.group(1)) if m else None
        rows.append({"q": q, "gold": gold, "pred": pred, "ok": pred == gold,
                     "format_ok": m is not None, "raw": text})

    n = len(rows)
    metrics = {
        "experiment": "N4-smoke-direct-fp32-eos",
        "n": n,
        "accuracy": sum(r["ok"] for r in rows) / n,
        "format_rate": sum(r["format_ok"] for r in rows) / n,
        "max_new": MAX_NEW,
        "device": device,
        "checkpoint": ckpt,
    }
    out = Path("/kaggle/working/n4_direct"); out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(rows, indent=2))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
    print(json.dumps(metrics, indent=2, sort_keys=True), flush=True)

    token = os.environ.get("HF_TOKEN")
    if not token:
        for p in sorted(glob.glob("/kaggle/input/**/token.txt", recursive=True)):
            if "kalia-hf-token" in p:
                token = Path(p).read_text().strip(); break
    if token:
        from huggingface_hub import HfApi
        api = HfApi(token=token)
        for name in ("metrics.json", "results.json"):
            api.upload_file(path_or_fileobj=str(out / name),
                            path_in_repo=f"evals/N4_smoke_direct_fp32_eos_{name}",
                            repo_id=HF_REPO)
        print("uploaded N4 direct artifacts", flush=True)


if __name__ == "__main__":
    main()
