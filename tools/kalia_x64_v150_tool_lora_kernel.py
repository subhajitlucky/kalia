"""Kaggle-only N2: tool-use LoRA on the frozen X64 150M.

Train a small LoRA on `Q -> EXPR: <arithmetic> -> RESULT: <answer>` using the
four N1 training templates. Evaluate on the two held-out templates with the
same N1 prompt and tool executor. No base weight changes; no laptop compute.
"""

from __future__ import annotations

import glob
import json
import os
import random
import re
import shutil
import subprocess
import sys
from pathlib import Path

import torch
import torch.nn.functional as F

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
HF_REPO = "kalia-lm/kalia-v150-run"
RANK = 16
ALPHA = 16
EPOCHS = 2
BATCH = 16
LR = 2e-4
MAX_LEN = 192
N_TRAIN_PER_TEMPLATE = 2000
N_EVAL_PER_TEMPLATE = 40
MAX_NEW = 48

TRAIN_TEMPLATES = [
    ("{name} has {a} apples. {name} buys {b} more. How many apples does {name} have now?",
     lambda a, b, c: a + b, lambda a, b, c: f"{a} + {b}"),
    ("{name} has {a} pencils. {name} gives away {b}. How many pencils does {name} have left?",
     lambda a, b, c: a - b, lambda a, b, c: f"{a} - {b}"),
    ("{name} has {a} boxes with {b} marbles in each. How many marbles are there in total?",
     lambda a, b, c: a * b, lambda a, b, c: f"{a} * {b}"),
    ("{name} has {a} candies and divides them equally among {b} friends. How many does each friend get?",
     lambda a, b, c: a // b, lambda a, b, c: f"{a} // {b}"),
]

EVAL_TEMPLATES = [
    ("{name} has {a} stickers, buys {b} more, then gives away {c}. How many stickers does {name} have left?",
     lambda a, b, c: a + b - c),
    ("{name} has {a} coins and {other} has {b}. How many more coins does {name} have?",
     lambda a, b, c: a - b),
]

NAMES = ["Alice", "Bob", "Chen", "Dara", "Eli", "Fatima", "Gita", "Hugo"]


def make_train(seed=2026):
    rng = random.Random(seed)
    records = []
    for templ, fn, expr_fn in TRAIN_TEMPLATES:
        for _ in range(N_TRAIN_PER_TEMPLATE):
            name = rng.choice(NAMES)
            if "candies" in templ:
                b = rng.randint(2, 9)
                ans = rng.randint(2, 12)
                a = b * ans
                c = 0
            elif "gives away" in templ:
                a = rng.randint(10, 80)
                b = rng.randint(1, a - 1)
                c = 0
            else:
                a = rng.randint(2, 60)
                b = rng.randint(2, 30)
                c = 0
            q = templ.format(name=name, other="Bob", a=a, b=b, c=c)
            records.append((f"Q: {q}\nEXPR:", f" {expr_fn(a, b, c)}\nRESULT: {int(fn(a,b,c))}\n"))
    rng.shuffle(records)
    return records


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
            else:
                a = rng.randint(10, 80)
                b = rng.randint(2, 30)
                c = rng.randint(1, a + b)
            q = templ.format(name=name, other=other, a=a, b=b, c=c)
            out.append((q, int(fn(a, b, c))))
    rng.shuffle(out)
    return out


def safe_eval(expr: str) -> int:
    import ast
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


def extract_expr(text: str) -> str:
    if "EXPR:" not in text:
        text = "EXPR:" + text
    m = re.search(r"EXPR:\s*([0-9+\-*/() %]+)", text)
    return m.group(1).strip() if m else ""


def fewshot_tool() -> str:
    rng = random.Random(11)
    lines = []
    for templ, fn, expr_fn in TRAIN_TEMPLATES:
        name = rng.choice(NAMES)
        if "candies" in templ:
            b = rng.randint(2, 9); ans = rng.randint(2, 12); a = b * ans; c = 0
        elif "gives away" in templ:
            a = rng.randint(10, 30); b = rng.randint(1, a - 1); c = 0
        else:
            a = rng.randint(2, 20); b = rng.randint(2, 10); c = 0
        q = templ.format(name=name, other="Bob", a=a, b=b, c=c)
        lines.append(f"Q: {q}\nEXPR: {expr_fn(a,b,c)}\nRESULT: {int(fn(a,b,c))}\n")
    return "\n".join(lines)


class ToolDataset(torch.utils.data.Dataset):
    def __init__(self, records, enc):
        self.items = []
        for prompt, target in records:
            p = enc.encode_ordinary(prompt)
            t = enc.encode_ordinary(target)
            ids = p + t
            labels = [-100] * len(p) + t
            self.items.append((ids[:MAX_LEN], labels[:MAX_LEN]))
    def __len__(self): return len(self.items)
    def __getitem__(self, i): return self.items[i]


def collate(batch, pad_id=50256):
    max_len = max(len(x) for x, _ in batch)
    ids = torch.full((len(batch), max_len), pad_id, dtype=torch.long)
    labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
    for i, (x, y) in enumerate(batch):
        ids[i, :len(x)] = torch.tensor(x)
        labels[i, :len(y)] = torch.tensor(y)
    return ids, labels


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
    from edit_compiler import apply_lora, lora_state_dict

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
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert device == "cuda"
    model.to(device)
    trainable = apply_lora(model, RANK, ALPHA)
    model.to(device)
    print("device", device, "trainable", trainable, flush=True)

    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    train_records = make_train()
    ds = ToolDataset(train_records, enc)
    loader = torch.utils.data.DataLoader(ds, batch_size=BATCH, shuffle=True,
                                         drop_last=True, collate_fn=collate)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                            lr=LR, weight_decay=0.0)
    scaler = torch.amp.GradScaler("cuda", enabled=True)
    model.train()
    step = 0
    for epoch in range(EPOCHS):
        for ids, labels in loader:
            ids, labels = ids.to(device), labels.to(device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.float16):
                _, loss = model(ids, targets=labels)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            scaler.step(opt)
            scaler.update()
            step += 1
            if step % 100 == 0:
                print(f"step {step} loss {float(loss):.4f}", flush=True)
    model.eval()

    def generate(prompt: str) -> str:
        ids = torch.tensor([enc.encode_ordinary(prompt)], dtype=torch.long, device=device)
        with torch.inference_mode():
            out = model.generate(ids, max_new_tokens=MAX_NEW, temperature=1.0, top_k=1)
        return enc.decode(out[0, ids.size(1):].tolist())

    prefix = fewshot_tool()
    examples = make_eval()
    rows = []
    for q, gold in examples:
        base_prompt = f"{prefix}\nQ: {q}\nEXPR:"
        text = generate(base_prompt)
        expr = extract_expr(text)
        pred = None; executed = False
        try:
            pred = safe_eval(expr); executed = True
        except Exception as exc:
            err = str(exc)
            text2 = generate(f"{base_prompt} {expr or ''}\nERROR: {err}\nEXPR:")
            expr2 = extract_expr(text2)
            try:
                pred = safe_eval(expr2); executed = True; text = text2
            except Exception:
                pass
        rows.append({"q": q, "gold": gold, "pred": pred, "ok": pred == gold,
                     "expr": expr, "executed": executed, "raw": text})

    acc = sum(r["ok"] for r in rows) / len(rows)
    metrics = {
        "experiment": "N2-tool-lora",
        "n": len(rows),
        "rank": RANK,
        "trainable": trainable,
        "steps": step,
        "tool_acc": acc,
        "tool_call_rate": sum(1 for r in rows if r["expr"]) / len(rows),
        "tool_exec_rate": sum(1 for r in rows if r["executed"]) / len(rows),
        "direct_baseline": 0.0125,
        "gain_pp": (acc - 0.0125) * 100,
        "gate_pass": acc >= 0.1125 and sum(1 for r in rows if r["expr"]) / len(rows) >= 0.8
                     and sum(1 for r in rows if r["executed"]) / len(rows) >= 0.9,
    }
    out = Path("/kaggle/working/n2_tool_lora"); out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(rows, indent=2))
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, sort_keys=True) + "\n")
    torch.save({"lora": lora_state_dict(model)}, out / "tool_lora.pt")
    print(json.dumps(metrics, indent=2, sort_keys=True), flush=True)

    api = HfApi(token=HF_TOKEN)
    for name in ("metrics.json", "results.json", "tool_lora.pt"):
        api.upload_file(path_or_fileobj=str(out / name),
                        path_in_repo=f"evals/N2_{name}", repo_id=HF_REPO)
    print("uploaded N2 artifacts", flush=True)


if __name__ == "__main__":
    main()
