"""Kaggle GPU: N4 1B-token in-model math/code continual pretraining.

Starts from the X64 150M, trains on the diverse v2 math/code corpus with
10% replay from the original 2.4B corpus, and evaluates on held-out arithmetic.
The new math/code data is procedural. Replay inherits the earlier corpus lineage. Multi-session: the kernel computes the
remaining token budget from the checkpoint and can be rerun until the target is
reached.
"""

from __future__ import annotations

import glob
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import torch

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

HF_BASE = "kalia-lm/kalia-v150-run"
HF_DATA = "kalia-lm/kalia-n4-data"
HF_RUN = "kalia-lm/kalia-n4-run"
COMMIT = "0d27bc87a5d8fa8dd8fd7ec41f2bafa8b6987154"
ROOT = Path("/kaggle/working/kalia")
TARGET_TOKENS = 1_000_000_000
TARGET_TOTAL_TOKENS = 2_517_106_688 + TARGET_TOKENS
MAX_MINUTES = 360
CONTEXT_LEN = 1024
MICRO_BATCH = 2
GRAD_ACCUM = 128


def sh(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def checkout_code() -> Path:
    """Fetch the exact training code, not the stale kalia-code-dev snapshot.

    The snapshot predates the generator fix that keeps resumed sessions from
    replaying the same data windows.
    """
    if ROOT.exists():
        sh(["rm", "-rf", str(ROOT)])
    sh(["git", "init", str(ROOT)])
    sh(["git", "-C", str(ROOT), "remote", "add", "origin",
        "https://github.com/subhajitlucky/kalia.git"])
    sh(["git", "-C", str(ROOT), "fetch", "--depth", "1", "origin", COMMIT])
    sh(["git", "-C", str(ROOT), "checkout", "FETCH_HEAD"])
    return ROOT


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

    out = Path("/kaggle/working/n4data")
    out.mkdir(parents=True, exist_ok=True)
    for name in ("train.bin", "val.bin"):
        dest = out / name
        if dest.exists() and dest.stat().st_size > 0:
            continue
        p = hf_hub_download(HF_DATA, f"v2/{name}", repo_type="dataset",
                            token=token, local_dir=str(out))
        src = Path(p)
        if src != dest:
            shutil.move(str(src), str(dest))
        print("data", name, dest.stat().st_size, flush=True)
    return out


def local_ckpt(token: str) -> Path:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError

    try:
        path = hf_hub_download(HF_RUN, "checkpoints/ckpt.pt", token=token,
                               local_dir="/kaggle/working/run")
    except LocalEntryNotFoundError:
        raise
    except EntryNotFoundError as exc:
        if os.environ.get("KALIA_INIT_N4") != "1":
            raise RuntimeError("N4 resume checkpoint missing. Set KALIA_INIT_N4=1 only for an empty new run.") from exc
        path = hf_hub_download(HF_BASE, "checkpoints/ckpt.pt", token=token,
                               local_dir="/kaggle/working/base")
        print("initializing N4 from X64", path, flush=True)
    else:
        print("resume from N4 run", path, flush=True)
    return Path(path)


def main() -> None:
    work = checkout_code()
    os.chdir(work)
    sys.path.insert(0, str(work))
    for req in ("train.py", "model.py", "optim.py", "data.py", "eval_val.py"):
        assert os.path.exists(req), f"{req} missing"

    token = find_token()
    os.environ["HF_TOKEN"] = token
    data_dir = download_data(token)
    ckpt = local_ckpt(token)
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    start_step = int(payload.get("step", 0))
    start_tokens = int(payload.get("tokens", 0))
    print("start step", start_step, "tokens", start_tokens, flush=True)

    world = max(1, torch.cuda.device_count())
    tokens_per_step = world * MICRO_BATCH * GRAD_ACCUM * CONTEXT_LEN
    remaining_tokens = max(0, TARGET_TOTAL_TOKENS - start_tokens)
    remaining_steps = int(math.ceil(remaining_tokens / tokens_per_step))
    print("world", world, "tokens/step", tokens_per_step,
          "remaining tokens", remaining_tokens,
          "remaining steps", remaining_steps, flush=True)

    replay_hits = sorted(glob.glob(
        "/kaggle/input/**/kalia-prep-v2b/data/train.bin", recursive=True))
    assert replay_hits, "kalia-prep-v2b replay shard not attached"
    replay_bin = replay_hits[0]
    print("replay", replay_bin, flush=True)

    config = Path("/kaggle/working/n4-1b.yaml")
    config.write_text(f'''model:
  vocab_size: 50257
  n_layer: 38
  n_head: 8
  n_embd: 512
  context_len: {CONTEXT_LEN}
  dropout: 0.0
  qk_norm: true
  logit_softcap: 30.0
train:
  optimizer: muon
  muon_learning_rate: 0.005
  muon_momentum: 0.95
  muon_weight_decay: 0.0
  ns_steps: 5
  micro_batch_size: {MICRO_BATCH}
  grad_accum_steps: {GRAD_ACCUM}
  max_steps: {start_step + remaining_steps}
  update_budget: {remaining_steps}
  learning_rate: 1.0e-4
  min_lr_ratio: 0.1
  warmup_steps: 100
  weight_decay: 0.1
  beta1: 0.9
  beta2: 0.95
  grad_clip: 1.0
  eval_interval: 500
  eval_steps: 50
  sample_interval: 0
  sample_tokens: 80
  checkpoint_interval_minutes: 30
  log_interval: 10
  seed: 2026
  rewarm: true
  replay_prob: 0.10
  replay_pattern: uniform
''')

    cmd = [sys.executable, "train.py",
           "--config", str(config),
           "--data-dir", str(data_dir),
           "--replay-bin", replay_bin,
           "--out-dir", "/kaggle/working/n4out",
           "--resume-from", str(ckpt),
           "--max-minutes", str(MAX_MINUTES),
           "--hub-repo", HF_RUN]
    if world >= 2:
        cmd = [sys.executable, "-m", "torch.distributed.run",
               "--nproc_per_node", str(world)] + cmd[1:]
    print("running:", cmd, flush=True)
    subprocess.run(cmd, check=True)

    final = Path("/kaggle/working/n4out/ckpt.pt")
    assert final.exists(), "training produced no checkpoint"
    ck = torch.load(final, map_location="cpu", weights_only=False)
    manifest = {
        "experiment": "N4-1b",
        "checkpoint": str(final),
        "start_step": start_step,
        "final_step": int(ck.get("step", -1)),
        "start_tokens": start_tokens,
        "final_tokens": int(ck.get("tokens", -1)),
        "target_tokens": TARGET_TOTAL_TOKENS,
        "target_update_tokens": TARGET_TOKENS,
        "world": world,
        "max_minutes": MAX_MINUTES,
        "data_dir": str(data_dir),
        "replay_bin": replay_bin,
    }
    Path("/kaggle/working/n4_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2, sort_keys=True), flush=True)

    from huggingface_hub import HfApi
    api = HfApi(token=token)
    api.create_repo(HF_RUN, private=True, exist_ok=True)
    api.upload_file(path_or_fileobj="/kaggle/working/n4_manifest.json",
                    path_in_repo="evals/N4_1b_manifest.json", repo_id=HF_RUN)
    print("uploaded N4 manifest", flush=True)


if __name__ == "__main__":
    main()
