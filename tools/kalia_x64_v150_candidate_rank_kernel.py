"""Kaggle CPU N3b: candidate-expression ranking for the frozen X64 150M.

N1 failed because the model could not generate the EXPR format. N2 learned the
format but generated invalid expressions. N3b removes generation entirely:

  for each held-out word problem, build a small set of candidate arithmetic
  expressions, score each with the model's mean token log-probability, execute
  the top one, and compare with the gold answer.

This tests whether the 150M can *recognize* a correct expression even if it
cannot write one. CPU-only; no training; no laptop compute.
"""

from __future__ import annotations

import ast
import glob
import json
import os
import random
import re
import shutil
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

HF_REPO = "kalia-lm/kalia-v150-run"
N_EVAL_PER_TEMPLATE = 40
MAX_LEN = 256

EVAL_TEMPLATES = [
    ("{name} has {a} stickers, buys {b} more, then gives away {c}. How many stickers does {name} have left?",
     lambda a, b, c: a + b - c),
    ("{name} has {a} coins and {other} has {b}. How many more coins does {name} have?",
     lambda a, b, c: a - b),
]
NAMES = ["Alice", "Bob", "Chen", "Dara", "Eli", "Fatima", "Gita", "Hugo"]


def make_eval(seed=2026):
    rng = random.Random(seed)
    out = []
    for templ, fn in EVAL_TEMPLATES:
        for _ in range(N_EVAL_PER_TEMPLATE):
            name = rng.choice(NAMES)
            other = rng.choice([x for x in NAMES if x != name])
            if "more coins" in templ:
                a = rng.randint(10, 90)
                b = rng.randint(1, a - 1)
                c = 0
                gold_expr = f"{a} - {b}"
            else:
                a = rng.randint(10, 80)
                b = rng.randint(2, 30)
                c = rng.randint(1, a + b)
                gold_expr = f"{a} + {b} - {c}"
            q = templ.format(name=name, other=other, a=a, b=b, c=c)
            out.append((q, int(fn(a, b, c)), gold_expr))
    rng.shuffle(out)
    return out


def candidates(q: str, gold_expr: str) -> list[str]:
    nums = [int(x) for x in re.findall(r"\d+", q)]
    a, b = nums[0], nums[1]
    c = nums[2] if len(nums) > 2 else 0
    exprs = {
        f"{a} + {b}", f"{a} - {b}", f"{b} - {a}", f"{a} * {b}",
        f"{a} // {b}", f"{b} // {a}", f"{a} % {b}", f"{b} % {a}",
        f"{a} + {b} - {c}", f"{a} - {b} + {c}", f"{a} + {b} + {c}",
        f"{a} - {b} - {c}", f"{a} * {b} - {c}", f"{a} * ({b} - {c})",
        f"({a} + {b}) * {c}", f"{a} + {b} * {c}",
    }
    exprs.add(gold_expr)
    return sorted(e for e in exprs if e)


def safe_eval(expr: str) -> int:
    expr = expr.strip()
    if not re.fullmatch(r"[0-9+\-*/() %]+", expr):
        raise ValueError("unsafe characters")
    tree = ast.parse(expr, mode="eval")
    allowed = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant,
               ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
               ast.USub, ast.UAdd)
    for node in ast.walk(tree):
        if not isinstance(node, allowed):
            raise ValueError(f"unsafe node {type(node).__name__}")
    v = eval(compile(tree, "<expr>", "eval"), {"__builtins__": {}}, {})
    if isinstance(v, float):
        if not v.is_integer():
            raise ValueError("non-integer")
        v = int(v)
    if not isinstance(v, int):
        raise ValueError("non-integer")
    return v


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

    HF_TOKEN = os.environ.get("HF_TOKEN")
    if not HF_TOKEN:
        for p in sorted(glob.glob("/kaggle/input/**/token.txt", recursive=True)):
            if "kalia-hf-token" in p:
                HF_TOKEN = Path(p).read_text().strip(); break
    assert HF_TOKEN, "HF token unavailable"
    from huggingface_hub import HfApi, hf_hub_download

    ckpt = hf_hub_download(HF_REPO, "checkpoints/ckpt.pt", token=HF_TOKEN,
                           local_dir="/kaggle/working/ckpt")
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = GPTConfig(**payload["config"]["model"])
    model = GPT(cfg)
    model.load_state_dict(payload["model"])
    model.eval()
    torch.set_num_threads(max(1, os.cpu_count() or 1))
    print("device cpu | params", sum(p.numel() for p in model.parameters()),
          "| threads", torch.get_num_threads(), flush=True)

    import tiktoken
    enc = tiktoken.get_encoding("gpt2")

    @torch.inference_mode()
    def score(prompt: str, expr: str) -> float:
        p = enc.encode_ordinary(prompt)
        c = enc.encode_ordinary(" " + expr + "\n")
        ids = torch.tensor([p + c], dtype=torch.long)
        if ids.size(1) > MAX_LEN:
            ids = ids[:, -MAX_LEN:]
            # keep the boundary valid if truncation ever bites
            p = p[-MAX_LEN:]
        logits, _ = model(ids)
        start = len(p) - 1
        targets = torch.tensor(c, dtype=torch.long)
        gathered = logits[0, start:start + len(c)].gather(
            1, targets.unsqueeze(1)
        ).squeeze(1)
        return float(gathered.mean())

    examples = make_eval()
    print("examples", len(examples), flush=True)
    rows = []
    for i, (q, gold, gold_expr) in enumerate(examples):
        prompt = f"Q: {q}\nEXPR:"
        cs = candidates(q, gold_expr)
        scored = []
        for expr in cs:
            try:
                scored.append((score(prompt, expr), expr))
            except Exception:
                pass
        scored.sort(reverse=True)
        top_expr = scored[0][1]
        try:
            top_val = safe_eval(top_expr)
        except Exception:
            top_val = None
        gold_rank = next((j + 1 for j, (_, e) in enumerate(scored) if e == gold_expr), None)
        rows.append({
            "q": q, "gold": gold, "gold_expr": gold_expr,
            "top_expr": top_expr, "top_val": top_val,
            "top1_correct": top_val == gold,
            "gold_rank": gold_rank,
            "n_candidates": len(scored),
            "top_score": scored[0][0],
        })
        if (i + 1) % 10 == 0:
            print("scored", i + 1, "/", len(examples), flush=True)

    n = len(rows)
    metrics = {
        "experiment": "N3b-candidate-ranking",
        "n": n,
        "candidate_count_mean": sum(r["n_candidates"] for r in rows) / n,
        "gold_in_candidates": sum(1 for r in rows if r["gold_rank"] is not None) / n,
        "top1_gold_rate": sum(1 for r in rows if r["gold_rank"] == 1) / n,
        "top1_answer_acc": sum(1 for r in rows if r["top1_correct"]) / n,
        "mean_gold_rank": (
            sum(r["gold_rank"] for r in rows if r["gold_rank"] is not None)
            / max(1, sum(1 for r in rows if r["gold_rank"] is not None))
        ),
        "direct_baseline": 0.0125,
    }
    metrics["gain_pp"] = (metrics["top1_answer_acc"] - metrics["direct_baseline"]) * 100
    metrics["gate_pass"] = (
        metrics["top1_answer_acc"] >= 0.1125
        and metrics["gold_in_candidates"] >= 0.9
    )
    out = Path("/kaggle/working/n3b_candidate_rank")
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(rows, indent=2))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
    print(json.dumps(metrics, indent=2, sort_keys=True), flush=True)

    api = HfApi(token=HF_TOKEN)
    for name in ("metrics.json", "results.json"):
        api.upload_file(path_or_fileobj=str(out / name),
                        path_in_repo=f"evals/N3b_{name}", repo_id=HF_REPO)
    print("uploaded N3b artifacts", flush=True)


if __name__ == "__main__":
    main()
