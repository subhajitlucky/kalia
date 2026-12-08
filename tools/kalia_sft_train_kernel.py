"""Kaggle GPU: X65 KALIA 150M chat SFT (human-written Dolly + OASST1).

Full fine-tune from the X64 150M base. Prompt tokens masked; loss on assistant
tokens only. No LoRA, no distillation, no teacher-generated data.

Pre-registration: docs/preregistrations/2026-12-06-X65-chat-150m.md
Data: kalia-lm/kalia-sft-data (manifest hashed by the CPU build kernel).
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

HF_BASE = "kalia-lm/kalia-v150-run"
HF_DATA = "kalia-lm/kalia-sft-data"
HF_RUN = "kalia-lm/kalia-chat-150m"
COMMIT = "033c5f8ec34f439559a94ee76720c4b9e75c7e79"
DATA_DIR = Path("/kaggle/working/sftdata")
OUT = Path("/kaggle/working/sftout")
MAX_MINUTES = 150
MICRO_BATCH = 4
GRAD_ACCUM = 8
LR = 1.0e-5
EPOCHS = 2
WARMUP_FRAC = 0.05
MIN_LR_RATIO = 0.10
WEIGHT_DECAY = 0.10
GRAD_CLIP = 1.0
MAX_LEN = 1024
BASE_SHA256 = "29f67da88e66157c1d6910741876e82a071391e22ec3f123d4a6a39b7091e6d3"
DATA_SHA256 = {
    "train.jsonl": "eaf0c67ffa72fd3fd979fccb940cecf7dfb30b00333d765d05e923b83b7f2dd6",
    "val.jsonl": "2204fb4f78b137e5f3795c34731258f02d40279cdf82355b1afc65c873e4ea34",
}


def sh(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def checkout_code() -> Path:
    root = Path("/kaggle/working/kalia")
    if root.exists():
        sh(["rm", "-rf", str(root)])
    sh(["git", "init", str(root)])
    sh(["git", "-C", str(root), "remote", "add", "origin",
        "https://github.com/subhajitlucky/kalia.git"])
    sh(["git", "-C", str(root), "fetch", "--depth", "1", "origin", COMMIT])
    sh(["git", "-C", str(root), "checkout", "FETCH_HEAD"])
    return root


def find_token() -> str:
    token = os.environ.get("HF_TOKEN")
    if not token:
        from kaggle_secrets import UserSecretsClient

        token = UserSecretsClient().get_secret("HF_TOKEN")
    if not token or not token.strip():
        raise SystemExit("Attach HF_TOKEN from Kaggle Secrets before launching this kernel")
    return token.strip()


def download_data(token: str) -> Path:
    from huggingface_hub import hf_hub_download

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    for name in ("train.jsonl", "val.jsonl", "manifest.json"):
        dest = DATA_DIR / name
        if dest.exists() and dest.stat().st_size > 0:
            continue
        p = hf_hub_download(HF_DATA, name, repo_type="dataset",
                            token=token, local_dir=str(DATA_DIR))
        src = Path(p)
        if src != dest:
            shutil.move(str(src), str(dest))
        print("data", name, dest.stat().st_size, flush=True)
    return DATA_DIR


def local_ckpt(token: str) -> Path:
    from huggingface_hub import hf_hub_download

    p = hf_hub_download(HF_BASE, "checkpoints/ckpt.pt", token=token,
                        local_dir="/kaggle/working/base")
    print("base checkpoint", p, flush=True)
    return Path(p)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_inputs(directory: Path, expected_hashes: dict[str, str]) -> None:
    for name, expected in expected_hashes.items():
        path = directory / name
        if not path.is_file() or sha256_file(path) != expected:
            raise SystemExit(f"Input hash mismatch or missing file: {name}")


def load_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def encode_example(rec: dict, enc) -> dict | None:
    """Return input ids and an assistant-only loss mask.

    The mask is over prediction positions: position t predicts token t+1.
    Assistant tokens start at prompt_len, so the first supervised position is
    prompt_len - 1.
    """
    user = rec["user"]
    text = rec["text"]
    prefix = f"User: {user}\nAssistant:"
    ids = enc.encode_ordinary(text)
    pre = enc.encode_ordinary(prefix)
    if len(ids) < 4 or len(ids) > MAX_LEN:
        return None
    # BPE can merge at the prefix boundary; verify and skip the rare mismatch.
    if len(pre) >= len(ids):
        return None
    if enc.decode(ids[:len(pre)]) != prefix:
        # Find the longest shared token prefix and use it if it still decodes
        # to the exact prompt.
        n = 0
        for a, b in zip(ids, pre):
            if a != b:
                break
            n += 1
        if n == 0 or enc.decode(ids[:n]) != prefix:
            return None
        pre = ids[:n]
    mask = torch.zeros(len(ids) - 1, dtype=torch.bool)
    start = max(0, len(pre) - 1)
    mask[start:] = True
    if not bool(mask.any()):
        return None
    return {"ids": ids, "mask": mask, "tokens": len(ids)}


def build_rows(records: list[dict], enc) -> list[dict]:
    out, skipped = [], 0
    for rec in records:
        ex = encode_example(rec, enc)
        if ex is None:
            skipped += 1
            continue
        out.append(ex)
    print("encoded", len(out), "skipped", skipped, flush=True)
    return out


class Batcher:
    """Length-bucketed batches: sort by length, chunk, shuffle batch order."""

    def __init__(self, rows: list[dict], batch_size: int, seed: int):
        self.rows = sorted(rows, key=lambda r: len(r["ids"]))
        self.batch_size = batch_size
        self.rng = random.Random(seed)

    def epoch(self):
        batches = [self.rows[i:i + self.batch_size]
                   for i in range(0, len(self.rows), self.batch_size)]
        self.rng.shuffle(batches)
        for batch in batches:
            yield self.collate(batch)

    @staticmethod
    def collate(batch: list[dict]):
        width = max(len(r["ids"]) for r in batch)
        x = torch.zeros(len(batch), width, dtype=torch.long)
        y = torch.zeros(len(batch), width, dtype=torch.long)
        m = torch.zeros(len(batch), width, dtype=torch.bool)
        for i, r in enumerate(batch):
            n = len(r["ids"])
            x[i, :n] = torch.tensor(r["ids"])
            y[i, :n - 1] = torch.tensor(r["ids"][1:])
            m[i, :n - 1] = r["mask"]
        return x, y, m


def lr_at(step: int, total: int) -> float:
    warmup = max(1, int(total * WARMUP_FRAC))
    if step < warmup:
        return LR * (step + 1) / warmup
    progress = (step - warmup) / max(1, total - warmup)
    coeff = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return LR * (MIN_LR_RATIO + (1 - MIN_LR_RATIO) * coeff)


@torch.no_grad()
def evaluate(model, rows: list[dict], device) -> float:
    model.eval()
    batcher = Batcher(rows, MICRO_BATCH, seed=0)
    total_loss, total_tokens = 0.0, 0
    for x, y, m in batcher.epoch():
        x, y, m = x.to(device), y.to(device), m.to(device)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            _, loss = model(x, targets=y, loss_mask=m)
        n = int(m.sum())
        total_loss += float(loss) * n
        total_tokens += n
    model.train()
    return total_loss / max(1, total_tokens)


def main() -> None:
    work = checkout_code()
    os.chdir(work)
    sys.path.insert(0, str(work))
    for req in ("model.py",):
        assert os.path.exists(req), f"{req} missing"

    token = find_token()
    os.environ["HF_TOKEN"] = token
    data_dir = download_data(token)
    verify_inputs(data_dir, DATA_SHA256)
    manifest = json.loads((data_dir / "manifest.json").read_text())
    for name, expected in DATA_SHA256.items():
        if manifest.get("files", {}).get(name, {}).get("sha256") != expected:
            raise SystemExit(f"Manifest hash mismatch: {name}")
    print("data manifest", json.dumps(manifest["counts"], sort_keys=True), flush=True)

    ckpt_path = local_ckpt(token)
    ckpt_sha = sha256_file(ckpt_path)
    if ckpt_sha != BASE_SHA256:
        raise SystemExit("Base checkpoint hash does not match registered X64")
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    from model import GPT, GPTConfig
    raw_cfg = payload.get("config") or {}
    if isinstance(raw_cfg.get("model"), dict):
        raw_cfg = raw_cfg["model"]
    base_cfg = {k: v for k, v in raw_cfg.items()
                if k in GPTConfig.__dataclass_fields__}
    if "n_layer" not in base_cfg:
        raise SystemExit(f"checkpoint config lacks model fields: {raw_cfg}")
    print("base step", payload.get("step"), "tokens", payload.get("tokens"),
          "sha", ckpt_sha[:16], "config", base_cfg, flush=True)

    import tiktoken

    enc = tiktoken.get_encoding("gpt2")
    train_recs = load_jsonl(data_dir / "train.jsonl")
    val_recs = load_jsonl(data_dir / "val.jsonl")
    print("records", len(train_recs), len(val_recs), flush=True)
    train_rows = build_rows(train_recs, enc)
    val_rows = build_rows(val_recs, enc)
    assert len(train_rows) > 5000 and len(val_rows) > 100

    device = torch.device("cuda")
    assert torch.cuda.is_available(), "CUDA required"
    torch.manual_seed(2026)
    random.seed(2026)
    torch.set_float32_matmul_precision("high")

    model = GPT(GPTConfig(**base_cfg))
    model.load_state_dict(payload["model"])
    model.to(device)
    model.train()
    print("params", sum(p.numel() for p in model.parameters()), flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=(0.9, 0.95),
                            weight_decay=WEIGHT_DECAY)
    scaler = torch.cuda.amp.GradScaler(enabled=True)
    steps_per_epoch = math.ceil(len(train_rows) / MICRO_BATCH)
    optim_steps_per_epoch = math.ceil(steps_per_epoch / GRAD_ACCUM)
    total_optim_steps = optim_steps_per_epoch * EPOCHS
    print("micro steps/epoch", steps_per_epoch,
          "optim steps/epoch", optim_steps_per_epoch,
          "total optim steps", total_optim_steps, flush=True)

    best_val = float("inf")
    best_state = None
    history = []
    t0 = time.time()
    global_step = 0
    tokens_seen = 0
    stop = False

    for epoch in range(EPOCHS):
        batcher = Batcher(train_rows, MICRO_BATCH, seed=2026 + epoch)
        opt.zero_grad(set_to_none=True)
        micro = 0
        for x, y, m in batcher.epoch():
            x, y, m = x.to(device), y.to(device), m.to(device)
            lr_now = lr_at(global_step, total_optim_steps)
            for group in opt.param_groups:
                group["lr"] = lr_now
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                _, loss = model(x, targets=y, loss_mask=m)
                scaled = loss / GRAD_ACCUM
            scaler.scale(scaled).backward()
            tokens_seen += int(m.sum())
            micro += 1
            if micro % GRAD_ACCUM == 0:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
                previous_scale = scaler.get_scale()
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
                if scaler.get_scale() < previous_scale:
                    print("optimizer update skipped due to non-finite gradients", flush=True)
                    if (time.time() - t0) / 60 > MAX_MINUTES:
                        print("MAX_MINUTES reached; stopping", flush=True)
                        stop = True
                        break
                    continue
                global_step += 1
                if global_step % 20 == 0:
                    rec = {"epoch": epoch, "step": global_step,
                           "loss": round(float(loss), 5), "lr": lr_now,
                           "minutes": round((time.time() - t0) / 60, 2)}
                    history.append(rec)
                    print(json.dumps(rec), flush=True)
                if (time.time() - t0) / 60 > MAX_MINUTES:
                    print("MAX_MINUTES reached; stopping", flush=True)
                    stop = True
                    break
        # Flush a partial accumulation window at epoch end.
        if not stop and micro % GRAD_ACCUM:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            previous_scale = scaler.get_scale()
            scaler.step(opt)
            scaler.update()
            opt.zero_grad(set_to_none=True)
            if scaler.get_scale() >= previous_scale:
                global_step += 1
            else:
                print("partial optimizer update skipped due to non-finite gradients", flush=True)

        val = evaluate(model, val_rows, device)
        print("epoch", epoch, "val_loss", round(val, 5),
              "minutes", round((time.time() - t0) / 60, 2), flush=True)
        history.append({"epoch": epoch, "val_loss": round(val, 5),
                        "step": global_step,
                        "minutes": round((time.time() - t0) / 60, 2)})
        if val < best_val:
            best_val = val
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            print("new best val", best_val, flush=True)
        if stop:
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    OUT.mkdir(parents=True, exist_ok=True)
    final = OUT / "ckpt.pt"
    torch.save({
        "model": model.state_dict(),
        "step": global_step,
        "tokens": tokens_seen,
        "config": payload["config"],
        "sft": {
            "base_repo": HF_BASE,
            "base_sha256": ckpt_sha,
            "base_step": payload.get("step"),
            "base_tokens": payload.get("tokens"),
            "dataset": HF_DATA,
            "data_manifest": manifest.get("files", {}),
            "lr": LR,
            "epochs": EPOCHS,
            "micro_batch": MICRO_BATCH,
            "grad_accum": GRAD_ACCUM,
            "best_val_loss": best_val,
            "template": "User: {user}\\nAssistant: {assistant}\\n",
            "prompt_masked": True,
        },
    }, final)
    final_sha = sha256_file(final)
    print("checkpoint", final, final.stat().st_size, final_sha[:16], flush=True)

    with (OUT / "train_log.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=["epoch", "step", "loss", "lr",
                                                "minutes", "val_loss"])
        writer.writeheader()
        for rec in history:
            writer.writerow(rec)

    result = {
        "experiment": "X65-chat-150m",
        "checkpoint": str(final),
        "checkpoint_sha256": final_sha,
        "checkpoint_bytes": final.stat().st_size,
        "base_repo": HF_BASE,
        "base_sha256": ckpt_sha,
        "base_step": payload.get("step"),
        "base_tokens": payload.get("tokens"),
        "dataset": HF_DATA,
        "data_counts": manifest["counts"],
        "train_examples": len(train_rows),
        "val_examples": len(val_rows),
        "assistant_tokens_seen": tokens_seen,
        "optim_steps": global_step,
        "best_val_loss": best_val,
        "config": {"lr": LR, "epochs": EPOCHS, "micro_batch": MICRO_BATCH,
                   "grad_accum": GRAD_ACCUM, "max_len": MAX_LEN,
                   "weight_decay": WEIGHT_DECAY, "warmup_frac": WARMUP_FRAC},
        "elapsed_minutes": round((time.time() - t0) / 60, 2),
        "history": history,
    }
    (OUT / "manifest.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "history"},
                     indent=2, sort_keys=True), flush=True)

    from huggingface_hub import HfApi
    api = HfApi(token=token)
    api.create_repo(HF_RUN, private=True, exist_ok=True)
    for name, path_in_repo in (
        ("ckpt.pt", "checkpoints/ckpt.pt"),
        ("train_log.csv", "logs/train_log.csv"),
        ("manifest.json", "evals/X65_manifest.json"),
    ):
        api.upload_file(path_or_fileobj=str(OUT / name),
                        path_in_repo=path_in_repo, repo_id=HF_RUN)
        print("uploaded", path_in_repo, flush=True)


if __name__ == "__main__":
    main()
