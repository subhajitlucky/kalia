"""Kaggle CPU: tiny GPT-2 BPE vs digit-spaced arithmetic ablation.

Trains a ~3.4M-parameter GPT on the same v2 math documents under two
tokenizations:
  - normal GPT-2 BPE
  - each number split into individual digits

Same model shape, same token budget, same held-out eval. No GPU. This is a
screening experiment for a possible digit-aware tokenizer in a future 150M.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

HF_DATA = "kalia-lm/kalia-n4-data"
HF_OUT = "kalia-lm/kalia-n4-digit-ablation"
N_TRAIN_TOKENS = 8_000_000
N_VAL_TOKENS = 1_000_000
STEPS = 6000
BATCH = 8
CONTEXT = 128
MAX_MINUTES = 70
MAX_NEW = 64
N_EVAL = 100
EOT = 50256


def find_code_root() -> str:
    hits = sorted(Path("/kaggle/input").glob("**/model.py"))
    preferred = [p for p in hits if "/kalia-code-dev/" in str(p)]
    assert preferred, f"kalia-code-dev not attached: {hits}"
    return str(preferred[0].parent)


def find_token() -> str:
    token = os.environ.get("HF_TOKEN")
    if token:
        return token
    for p in sorted(Path("/kaggle/input").glob("**/token.txt")):
        if "kalia-hf-token" in str(p):
            return p.read_text().strip()
    raise SystemExit("HF token unavailable")


def spaced(text: str) -> str:
    return re.sub(r"\d+", lambda m: " ".join(m.group(0)), text)


def write_normal(prefix: np.ndarray, path: Path) -> int:
    eot = np.flatnonzero(prefix == EOT)
    assert len(eot) > 10
    cut = int(eot[-1]) + 1
    arr = np.asarray(prefix[:cut], dtype=np.uint16)
    arr.tofile(path)
    return int(arr.size)


def write_digit(prefix: np.ndarray, enc, path: Path) -> int:
    eot = np.flatnonzero(prefix == EOT)
    starts = np.concatenate(([0], eot[:-1] + 1))
    ends = eot
    buf = []
    written = 0
    with path.open("wb") as f:
        for s, e in zip(starts, ends):
            text = enc.decode(prefix[int(s):int(e)].tolist())
            ids = enc.encode_ordinary(spaced(text)) + [EOT]
            buf.extend(ids)
            if len(buf) >= 1_000_000:
                arr = np.asarray(buf, dtype=np.uint16)
                arr.tofile(f)
                written += arr.size
                buf.clear()
        if buf:
            arr = np.asarray(buf, dtype=np.uint16)
            arr.tofile(f)
            written += arr.size
    return written


def train_arm(name, train_path, val_path, cfg, steps, max_minutes, enc):
    from data import TokenDataset
    from model import GPT

    model = GPT(cfg)
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4,
                            betas=(0.9, 0.95), weight_decay=0.1)
    ds = TokenDataset(train_path, CONTEXT)
    val_ds = TokenDataset(val_path, CONTEXT)
    device = torch.device("cpu")
    t0 = time.time()
    done = 0
    last = float("nan")
    for step in range(steps):
        if (time.time() - t0) / 60 >= max_minutes:
            break
        x, y, attn, loss_mask = ds.get_batch(BATCH, device, return_masks=True)
        logits, loss = model(x, targets=y, attn_mask=attn, loss_mask=loss_mask)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        done += 1
        last = float(loss.detach())
        if done % 100 == 0:
            print(name, "step", done, "loss", f"{last:.4f}",
                  "min", f"{(time.time() - t0) / 60:.1f}", flush=True)

    model.eval()
    vals = []
    with torch.no_grad():
        for _ in range(20):
            x, y, attn, loss_mask = val_ds.get_batch(BATCH, device, return_masks=True)
            _, loss = model(x, targets=y, attn_mask=attn, loss_mask=loss_mask)
            vals.append(float(loss))
    val_loss = sum(vals) / len(vals)
    print(name, "done", done, "val_loss", f"{val_loss:.4f}", flush=True)
    return model, {"steps": done, "tokens_seen": done * BATCH * CONTEXT,
                   "train_loss_last": last, "val_loss": val_loss,
                   "minutes": (time.time() - t0) / 60}


def evaluate(model, problems, enc, digit: bool):
    rows = []
    for rec in problems:
        q = spaced(rec["q"]) if digit else rec["q"]
        prompt = f"Q: {q}\nA:"
        ids = torch.tensor([enc.encode_ordinary(prompt)], dtype=torch.long)
        with torch.inference_mode():
            out = model.generate(ids, max_new_tokens=MAX_NEW,
                                 temperature=1.0, top_k=1)
        text = enc.decode(out[0, ids.size(1):].tolist())
        if digit:
            m = re.search(r"The answer is\s*(-?\s*\d(?:\s*\d)*)", text)
            pred = int(re.sub(r"\s+", "", m.group(1))) if m else None
        else:
            m = re.search(r"The answer is\s*(-?\d+)", text)
            pred = int(m.group(1)) if m else None
        rows.append({"q": rec["q"], "gold": rec["gold"], "pred": pred,
                     "ok": pred == rec["gold"], "format_ok": m is not None,
                     "family": rec["family"], "raw": text})
    n = len(rows)
    by_family = {}
    for row in rows:
        d = by_family.setdefault(row["family"], {"n": 0, "ok": 0})
        d["n"] += 1
        d["ok"] += int(row["ok"])
    for d in by_family.values():
        d["acc"] = d["ok"] / d["n"]
    metrics = {
        "n": n,
        "accuracy": sum(r["ok"] for r in rows) / n,
        "format_rate": sum(r["format_ok"] for r in rows) / n,
        "by_family": by_family,
    }
    return metrics, rows


def main() -> None:
    token = find_token()
    os.environ["HF_TOKEN"] = token
    code_root = find_code_root()
    work = "/kaggle/working/kalia"
    if not os.path.exists(work):
        shutil.copytree(code_root, work)
    os.chdir(work)
    sys.path.insert(0, work)
    torch.set_num_threads(max(1, os.cpu_count() or 1))

    from huggingface_hub import HfApi, hf_hub_download
    data = Path("/kaggle/working/digitdata")
    data.mkdir(parents=True, exist_ok=True)
    train_bin = Path(hf_hub_download(HF_DATA, "v2/train.bin", repo_type="dataset",
                                     token=token, local_dir=str(data)))
    val_bin = Path(hf_hub_download(HF_DATA, "v2/val.bin", repo_type="dataset",
                                   token=token, local_dir=str(data)))
    if train_bin != data / "train.bin":
        shutil.move(str(train_bin), str(data / "train.bin"))
    if val_bin != data / "val.bin":
        shutil.move(str(val_bin), str(data / "val.bin"))
    eval_path = Path(hf_hub_download(HF_DATA, "v2/eval_problems.json",
                                     repo_type="dataset", token=token,
                                     local_dir=str(data)))

    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    train_toks = np.memmap(data / "train.bin", dtype=np.uint16, mode="r")
    val_toks = np.memmap(data / "val.bin", dtype=np.uint16, mode="r")
    train_prefix = np.asarray(train_toks[:N_TRAIN_TOKENS])
    val_prefix = np.asarray(val_toks[:N_VAL_TOKENS])

    normal_train = data / "normal_train.bin"
    digit_train = data / "digit_train.bin"
    normal_val = data / "normal_val.bin"
    digit_val = data / "digit_val.bin"
    n_normal = write_normal(train_prefix, normal_train)
    n_digit = write_digit(train_prefix, enc, digit_train)
    v_normal = write_normal(val_prefix, normal_val)
    v_digit = write_digit(val_prefix, enc, digit_val)
    print("tokens", n_normal, n_digit, v_normal, v_digit, flush=True)

    from model import GPTConfig
    cfg = GPTConfig(vocab_size=50257, n_layer=4, n_head=4, n_embd=64,
                    context_len=CONTEXT, dropout=0.0, qk_norm=True,
                    logit_softcap=30.0)
    problems = json.loads(eval_path.read_text())[:N_EVAL]

    normal_model, normal_train_metrics = train_arm(
        "normal", normal_train, normal_val, cfg, STEPS, MAX_MINUTES, enc)
    normal_eval, normal_rows = evaluate(normal_model, problems, enc, False)
    digit_model, digit_train_metrics = train_arm(
        "digit", digit_train, digit_val, cfg, STEPS, MAX_MINUTES, enc)
    digit_eval, digit_rows = evaluate(digit_model, problems, enc, True)

    summary = {
        "experiment": "N4-digit-ablation",
        "corpus_prefix_tokens": N_TRAIN_TOKENS,
        "n_val_tokens": N_VAL_TOKENS,
        "steps_target": STEPS,
        "batch": BATCH,
        "context": CONTEXT,
        "normal": {**normal_train_metrics, **normal_eval},
        "digit": {**digit_train_metrics, **digit_eval},
    }
    summary["delta_accuracy"] = summary["digit"]["accuracy"] - summary["normal"]["accuracy"]
    summary["delta_val_loss"] = summary["digit"]["val_loss"] - summary["normal"]["val_loss"]
    out = Path("/kaggle/working/digit_ablation")
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    (out / "normal_results.json").write_text(json.dumps(normal_rows, indent=2) + "\n")
    (out / "digit_results.json").write_text(json.dumps(digit_rows, indent=2) + "\n")
    torch.save(normal_model.state_dict(), out / "normal_model.pt")
    torch.save(digit_model.state_dict(), out / "digit_model.pt")
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)

    api = HfApi(token=token)
    api.create_repo(HF_OUT, private=True, exist_ok=True)
    for name in ("summary.json", "normal_results.json", "digit_results.json",
                 "normal_model.pt", "digit_model.pt"):
        api.upload_file(path_or_fileobj=str(out / name),
                        path_in_repo=f"evals/{name}", repo_id=HF_OUT)
    print("uploaded digit ablation", flush=True)


if __name__ == "__main__":
    main()
