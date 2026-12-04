"""Kaggle TPU smoke: can the X64 150M train under PyTorch/XLA?

Runs a few steps on the clean base with a manual SDPA fallback, AdamW, document
masks, and 8 TPU replicas. No base overwrite; writes a small smoke report.
"""

from __future__ import annotations

import glob
import json
import os
import shutil
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HF_BASE = "kalia-lm/kalia-v150-run"
HF_DATA = "kalia-lm/kalia-n4-data"
HF_OUT = "kalia-lm/kalia-n4-tpu"
SMOKE_STEPS = 10
BATCH = 8
CONTEXT = 1024


def manual_sdpa(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False):
    scale = q.size(-1) ** -0.5
    attn = torch.matmul(q, k.transpose(-2, -1)) * scale
    if is_causal:
        t = q.size(-2)
        mask = torch.tril(torch.ones(t, t, dtype=torch.bool, device=q.device))
        attn = attn.masked_fill(~mask, float("-inf"))
    if attn_mask is not None:
        attn = attn.masked_fill(~attn_mask, float("-inf"))
    attn = F.softmax(attn, dim=-1)
    if dropout_p > 0:
        attn = F.dropout(attn, p=dropout_p, training=True)
    return torch.matmul(attn, v)


F.scaled_dot_product_attention = manual_sdpa


def find_code_root() -> str:
    hits = sorted(glob.glob("/kaggle/input/**/train.py", recursive=True))
    preferred = [p for p in hits if "/kalia-code-dev/" in p]
    assert preferred, f"kalia-code-dev not attached: {hits}"
    return os.path.dirname(preferred[0])


def find_token() -> str:
    token = os.environ.get("HF_TOKEN")
    if token:
        return token
    for p in sorted(glob.glob("/kaggle/input/**/token.txt", recursive=True)):
        if "kalia-hf-token" in p:
            return Path(p).read_text().strip()
    raise SystemExit("HF token unavailable")


def _mp_fn(index, data_path: str, base_ckpt: str):
    import sys
    sys.path.insert(0, "/kaggle/working/kalia")
    import torch_xla.core.xla_model as xm
    import torch_xla.runtime as xr
    import torch_xla
    from data import TokenDataset
    from model import GPT, GPTConfig

    torch.manual_seed(2026 + index)
    device = xm.xla_device()
    payload = torch.load(base_ckpt, map_location="cpu", weights_only=False)
    model = GPT(GPTConfig(**payload["config"]["model"]))
    model.load_state_dict(payload["model"])
    model = model.to(device).to(torch.bfloat16)
    ds = TokenDataset(Path(data_path), CONTEXT)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4,
                            betas=(0.9, 0.95), weight_decay=0.1)
    t0 = time.time()
    last = 0.0
    for step in range(SMOKE_STEPS):
        x, y, attn, loss_mask = ds.get_batch(BATCH, device, return_masks=True)
        logits, loss = model(x, targets=y, attn_mask=attn,
                             loss_mask=loss_mask)
        loss.backward()
        xm.reduce_gradients(opt)
        xm.optimizer_step(opt)
        opt.zero_grad()
        xm.mark_step()
        last = float(loss.detach().cpu())
        if xm.is_master_ordinal():
            print("step", step + 1, "loss", f"{last:.4f}",
                  "sec", f"{time.time() - t0:.1f}", flush=True)
    if xm.is_master_ordinal():
        world = xr.world_size()
        result = {
            "experiment": "N4-tpu-smoke",
            "steps": SMOKE_STEPS,
            "batch": BATCH,
            "context": CONTEXT,
            "replicas": int(world),
            "tokens": SMOKE_STEPS * BATCH * CONTEXT * int(world),
            "final_loss": last,
            "seconds": time.time() - t0,
            "device": str(device),
            "torch_xla": torch_xla.__version__,
            "dtype": "bfloat16",
            "optimizer": "adamw",
        }
        out = Path("/kaggle/working/tpu_smoke.json")
        out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        print(json.dumps(result, indent=2, sort_keys=True), flush=True)
        from huggingface_hub import HfApi
        api = HfApi(token=os.environ["HF_TOKEN"])
        api.create_repo(HF_OUT, private=True, exist_ok=True)
        api.upload_file(path_or_fileobj=str(out),
                        path_in_repo="evals/tpu_smoke.json", repo_id=HF_OUT)
        print("uploaded TPU smoke", flush=True)


def configure_tpu_env() -> dict[str, str]:
    """Drop Kaggle's stale single-address TPU settings before XLA starts.

    The TPU image exports ``TPU_PROCESS_ADDRESSES=local``. torch_xla's
    ``configure_topology`` uses ``setdefault``, so that value survives and
    libtpu expects the slice's 8 worker addresses but sees one. Removing it
    lets torch_xla build the local address list itself.
    """
    removed = {}
    for key in (
        "TPU_PROCESS_ADDRESSES",
        "CLOUD_TPU_TASK_ID",
        "TPU_VISIBLE_CHIPS",
    ):
        value = os.environ.pop(key, None)
        if value is not None:
            removed[key] = value
    return removed


def main() -> None:
    removed = configure_tpu_env()
    print("removed TPU env", removed, flush=True)
    token = find_token()
    os.environ["HF_TOKEN"] = token
    code_root = find_code_root()
    work = "/kaggle/working/kalia"
    if not os.path.exists(work):
        shutil.copytree(code_root, work)
    os.chdir(work)
    sys.path.insert(0, work)

    from huggingface_hub import hf_hub_download
    data_dir = Path("/kaggle/working/n4data")
    data_dir.mkdir(parents=True, exist_ok=True)
    train = Path(hf_hub_download(HF_DATA, "v2/train.bin", repo_type="dataset",
                                 token=token, local_dir=str(data_dir)))
    if train != data_dir / "train.bin":
        shutil.move(str(train), str(data_dir / "train.bin"))
    base_ckpt = hf_hub_download(HF_BASE, "checkpoints/ckpt.pt", token=token,
                                local_dir="/kaggle/working/base")
    print("data", (data_dir / "train.bin").stat().st_size,
          "base", base_ckpt, flush=True)

    import torch_xla
    import torch_xla.distributed.xla_multiprocessing as xmp
    print(
        "torch_xla",
        torch_xla.__version__,
        "accelerator",
        os.environ.get("TPU_ACCELERATOR_TYPE"),
        "process_addresses",
        os.environ.get("TPU_PROCESS_ADDRESSES"),
        flush=True,
    )
    args = (str(data_dir / "train.bin"), str(base_ckpt))
    xmp.spawn(_mp_fn, args=args, nprocs=None, start_method="fork")


if __name__ == "__main__":
    main()
