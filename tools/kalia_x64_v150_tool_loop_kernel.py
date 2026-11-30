"""Kaggle-only Experiment N1: can the final X64 150M use a calculator?

Three arms on held-out arithmetic word-problem templates:
  A. direct answer
  B. tool call: model writes an arithmetic expression, Python executes it
  C. tool + one repair if execution fails

No training. No laptop compute. The checkpoint is downloaded from HF; results
are uploaded to HF. This tests the 2040 neurosymbolic principle now.
"""

from __future__ import annotations

import ast
import glob
import hashlib
import json
import os
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path

import torch

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
HF_REPO = "kalia-lm/kalia-v150-run"
N_EVAL = 80
MAX_NEW = 48

# Training templates: used only in the few-shot prompt.
TRAIN_TEMPLATES = [
    ("{name} has {a} apples. {name} buys {b} more. How many apples does {name} have now?", lambda a, b, c: a + b),
    ("{name} has {a} pencils. {name} gives away {b}. How many pencils does {name} have left?", lambda a, b, c: a - b),
    ("{name} has {a} boxes with {b} marbles in each. How many marbles are there in total?", lambda a, b, c: a * b),
    ("{name} has {a} candies and divides them equally among {b} friends. How many does each friend get?", lambda a, b, c: a // b),
]

# Held-out templates: never shown in the few-shot prompt.
EVAL_TEMPLATES = [
    ("{name} has {a} stickers, buys {b} more, then gives away {c}. How many stickers does {name} have left?",
     lambda a, b, c: a + b - c),
    ("{name} has {a} coins and {other} has {b}. How many more coins does {name} have?", lambda a, b, c: a - b),
]

NAMES = ["Alice", "Bob", "Chen", "Dara", "Eli", "Fatima", "Gita", "Hugo"]


def make_examples(n_per_template: int, seed: int):
    rng = random.Random(seed)
    out = []
    for templ, fn in EVAL_TEMPLATES:
        for _ in range(n_per_template):
            name = rng.choice(NAMES)
            other = rng.choice([x for x in NAMES if x != name])
            a = rng.randint(10, 80)
            b = rng.randint(2, 30)
            c = rng.randint(1, max(1, a + b - 1))
            if "more coins" in templ:
                a = rng.randint(10, 90)
                b = rng.randint(1, a - 1)
                c = 0
            if "gives away" in templ:
                # keep the answer non-negative
                c = rng.randint(1, a + b)
            q = templ.format(name=name, other=other, a=a, b=b, c=c)
            out.append((q, int(fn(a, b, c))))
    rng.shuffle(out)
    return out[:n_per_template * len(EVAL_TEMPLATES)]


def fewshot_direct() -> str:
    rng = random.Random(7)
    lines = []
    for templ, fn in TRAIN_TEMPLATES:
        name = rng.choice(NAMES)
        a, b = rng.randint(2, 20), rng.randint(2, 10)
        c = 0
        q = templ.format(name=name, other="Bob", a=a, b=b, c=c)
        lines.append(f"Q: {q}\nA: {int(fn(a, b, c))}\n")
    return "\n".join(lines)


def fewshot_tool() -> str:
    rng = random.Random(11)
    lines = []
    for templ, fn in TRAIN_TEMPLATES:
        name = rng.choice(NAMES)
        a, b = rng.randint(2, 20), rng.randint(2, 10)
        c = 0
        q = templ.format(name=name, other="Bob", a=a, b=b, c=c)
        if "buys" in q and "gives away" not in q:
            expr = f"{a} + {b}"
        elif "gives away" in q:
            expr = f"{a} - {b}"
        elif "boxes" in q:
            expr = f"{a} * {b}"
        else:
            expr = f"{a} // {b}"
        lines.append(f"Q: {q}\nEXPR: {expr}\nRESULT: {int(fn(a, b, c))}\n")
    return "\n".join(lines)


_ALLOWED = (
    ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant,
    ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow,
    ast.USub, ast.UAdd,
)


def safe_eval(expr: str) -> int:
    expr = expr.strip()
    if not re.fullmatch(r"[0-9+\-*/() %]+", expr):
        raise ValueError("unsafe characters")
    tree = ast.parse(expr, mode="eval")
    for node in ast.walk(tree):
        if not isinstance(node, _ALLOWED):
            raise ValueError(f"unsafe node {type(node).__name__}")
    value = eval(compile(tree, "<expr>", "eval"), {"__builtins__": {}}, {})
    if isinstance(value, float):
        if not value.is_integer():
            raise ValueError("non-integer result")
        value = int(value)
    if not isinstance(value, int):
        raise ValueError("non-integer result")
    return value


def first_int(text: str) -> int | None:
    m = re.search(r"-?\d+", text)
    return int(m.group(0)) if m else None


def extract_expr(text: str) -> str:
    m = re.search(r"EXPR:\s*([0-9+\-*/() %]+)", text)
    return m.group(1).strip() if m else ""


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
    from model import GPT, GPTConfig  # noqa: E402

    HF_TOKEN = os.environ.get("HF_TOKEN")
    if not HF_TOKEN:
        try:
            from kaggle_secrets import UserSecretsClient
            HF_TOKEN = UserSecretsClient().get_secret("HF_TOKEN")
        except Exception as exc:
            print("HF secret unavailable:", exc, flush=True)
    if not HF_TOKEN:
        for p in sorted(glob.glob("/kaggle/input/**/token.txt", recursive=True)):
            if "kalia-hf-token" in p:
                HF_TOKEN = Path(p).read_text().strip()
                break
    assert HF_TOKEN, "HF token unavailable"
    from huggingface_hub import HfApi, hf_hub_download

    ckpt = hf_hub_download(HF_REPO, "checkpoints/ckpt.pt", token=HF_TOKEN,
                           local_dir="/kaggle/working/ckpt")
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    cfg = GPTConfig(**payload["config"]["model"])
    model = GPT(cfg)
    model.load_state_dict(payload["model"])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()
    if device == "cuda":
        model = model.half()
    print("device", device, "params", sum(p.numel() for p in model.parameters()), flush=True)

    try:
        import tiktoken
    except ImportError:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tiktoken"], check=True)
        import tiktoken
    enc = tiktoken.get_encoding("gpt2")

    def generate(prompt: str) -> str:
        ids = torch.tensor([enc.encode(prompt)], dtype=torch.long, device=device)
        with torch.inference_mode():
            out = model.generate(ids, max_new_tokens=MAX_NEW, temperature=1.0, top_k=1)
        return enc.decode(out[0, ids.size(1):].tolist())

    direct_prefix = fewshot_direct()
    tool_prefix = fewshot_tool()
    examples = make_examples(N_EVAL // len(EVAL_TEMPLATES), seed=2026)
    print("eval examples", len(examples), flush=True)

    def run_direct(q):
        text = generate(f"{direct_prefix}\nQ: {q}\nA:")
        return first_int(text), text

    def run_tool(q, repair=False):
        prompt = f"{tool_prefix}\nQ: {q}\nEXPR:"
        text = generate(prompt)
        expr = extract_expr("EXPR:" + text)
        try:
            val = safe_eval(expr)
            return val, text, expr, True
        except Exception as exc:
            if not repair:
                return None, text, expr, False
            repair_prompt = (
                f"{tool_prefix}\nQ: {q}\nEXPR: {expr or '(none)'}\n"
                f"ERROR: {exc}\nGive only a valid arithmetic expression after EXPR:\nEXPR:"
            )
            text2 = generate(repair_prompt)
            expr2 = extract_expr("EXPR:" + text2)
            try:
                val = safe_eval(expr2)
                return val, text2, expr2, True
            except Exception:
                return None, text2, expr2, False

    results = {"direct": [], "tool": [], "tool_repair": []}
    for q, gold in examples:
        val, text = run_direct(q)
        results["direct"].append({"q": q, "gold": gold, "pred": val, "ok": val == gold, "raw": text})
        val, text, expr, executed = run_tool(q, repair=False)
        results["tool"].append({"q": q, "gold": gold, "pred": val, "ok": val == gold,
                                "expr": expr, "executed": executed, "raw": text})
        val, text, expr, executed = run_tool(q, repair=True)
        results["tool_repair"].append({"q": q, "gold": gold, "pred": val, "ok": val == gold,
                                       "expr": expr, "executed": executed, "raw": text})

    def score(rows):
        return sum(1 for r in rows if r["ok"]) / len(rows)

    metrics = {
        "experiment": "N1-tool-loop",
        "n": len(examples),
        "max_new_tokens": MAX_NEW,
        "device": device,
        "direct_acc": score(results["direct"]),
        "tool_acc": score(results["tool"]),
        "tool_repair_acc": score(results["tool_repair"]),
        "tool_call_rate": sum(1 for r in results["tool"] if r["expr"]) / len(examples),
        "tool_exec_rate": sum(1 for r in results["tool"] if r["executed"]) / len(examples),
        "repair_exec_rate": sum(1 for r in results["tool_repair"] if r["executed"]) / len(examples),
    }
    metrics["tool_gain_pp"] = (metrics["tool_acc"] - metrics["direct_acc"]) * 100
    metrics["repair_gain_pp"] = (metrics["tool_repair_acc"] - metrics["direct_acc"]) * 100
    metrics["gate_pass"] = (
        (metrics["tool_gain_pp"] >= 10 or metrics["repair_gain_pp"] >= 10)
        and metrics["tool_call_rate"] >= 0.8
        and metrics["tool_exec_rate"] >= 0.9
    )
    out = Path("/kaggle/working/n1_tool_loop")
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(results, indent=2))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
    print(json.dumps(metrics, indent=2, sort_keys=True), flush=True)

    api = HfApi(token=HF_TOKEN)
    for name in ("results.json", "metrics.json"):
        api.upload_file(path_or_fileobj=str(out / name),
                        path_in_repo=f"evals/N1_{name}", repo_id=HF_REPO)
    print("uploaded N1 artifacts", flush=True)


if __name__ == "__main__":
    main()
