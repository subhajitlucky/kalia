"""Kaggle GPU: N4 10B-token in-model math/code continual pretraining.

Consumes the v2 train shard (900M) for the 1B pilot, then v3 shards 01-08 and the v4 hard shard for
the remaining 9B. Each session trains on one shard bucket, mixes 10% replay
from the original 2.4B corpus, checkpoints every 30 minutes, and can resume
across Kaggle sessions. Procedural math/code plus historical replay. The X64 base remains frozen.
"""

from __future__ import annotations

import glob
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

HF_BASE = "kalia-lm/kalia-v150-run"
HF_DATA = "kalia-lm/kalia-n4-data"
HF_RUN = "kalia-lm/kalia-n4-run"
BASE_TOKENS = 2_517_106_688
PILOT_TOKENS = 1_000_000_000
SHARD_TOKENS = 1_000_000_000
BASIC_SHARDS = 8
TARGET_TOKENS = 10_000_000_000
TARGET_TOTAL_TOKENS = BASE_TOKENS + TARGET_TOKENS
MAX_MINUTES = 360
CONTEXT_LEN = 1024
MICRO_BATCH = 2
GRAD_ACCUM = 128


def find_code_root() -> str:
    hits = sorted(glob.glob("/kaggle/input/**/train.py", recursive=True))
    preferred = [p for p in hits if "/kalia-code-dev/" in p]
    assert preferred, f"kalia-code-dev not attached: {hits}"
    return os.path.dirname(preferred[0])


def find_token() -> str:
    token = os.environ.get("HF_TOKEN")
    if not token:
        from kaggle_secrets import UserSecretsClient

        token = UserSecretsClient().get_secret("HF_TOKEN")
    if not token or not token.strip():
        raise SystemExit("Attach HF_TOKEN from Kaggle Secrets before launching this kernel")
    return token.strip()


def shard_window(progress: int) -> tuple[str, int]:
    if not 0 <= progress < TARGET_TOKENS:
        raise ValueError(f"Progress outside training budget: {progress}")
    if progress < PILOT_TOKENS:
        return "v2/train.bin", PILOT_TOKENS
    idx = 1 + (progress - PILOT_TOKENS) // SHARD_TOKENS
    if idx <= BASIC_SHARDS:
        return f"v3/shard_{idx:02d}.bin", PILOT_TOKENS + idx * SHARD_TOKENS
    return "v4/hard_01.bin", TARGET_TOKENS


def download_data(token: str, relpath: str, root=Path("/kaggle/working/n4data")):
    from huggingface_hub import HfApi, hf_hub_download

    info = HfApi(token=token).dataset_info(HF_DATA, files_metadata=True)
    entries = {entry.rfilename: entry for entry in info.siblings}
    root.mkdir(parents=True, exist_ok=True)
    view = Path(tempfile.mkdtemp(prefix="session-", dir=root))
    digests = {}
    for filename, remote in (("train.bin", relpath), ("val.bin", "v2/val.bin")):
        expected = entries[remote].lfs.sha256
        source = Path(hf_hub_download(HF_DATA, remote, repo_type="dataset",
                                      revision=info.sha, token=token, cache_dir=str(root / "cache")))
        with source.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        if digest != expected:
            raise RuntimeError(f"SHA-256 mismatch for {remote} at {info.sha}")
        (view / filename).symlink_to(source.resolve())
        digests[remote] = digest
    return view, info.sha, digests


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
    code_root = find_code_root()
    work = "/kaggle/working/kalia"
    if not os.path.exists(work):
        shutil.copytree(code_root, work)
    os.chdir(work)
    sys.path.insert(0, work)
    for req in ("train.py", "model.py", "optim.py", "data.py", "eval_val.py"):
        assert os.path.exists(req), f"{req} missing"

    token = find_token()
    os.environ["HF_TOKEN"] = token
    ckpt = local_ckpt(token)
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    start_step = int(payload.get("step", 0))
    start_tokens = int(payload.get("tokens", 0))
    progress = max(0, start_tokens - BASE_TOKENS)
    print("start step", start_step, "tokens", start_tokens,
          "math progress", progress, flush=True)
    if progress >= TARGET_TOKENS:
        print("10B target already reached; nothing to train", flush=True)
        return

    relpath, boundary = shard_window(progress)
    data_dir, data_revision, data_hashes = download_data(token, relpath)
    session_end = BASE_TOKENS + boundary
    remaining_session = max(0, session_end - start_tokens)
    print("data", relpath, "session end tokens", session_end,
          "session tokens", remaining_session, flush=True)

    world = max(1, torch.cuda.device_count())
    tokens_per_step = world * MICRO_BATCH * GRAD_ACCUM * CONTEXT_LEN
    remaining_steps = int(math.ceil(remaining_session / tokens_per_step))
    print("world", world, "tokens/step", tokens_per_step,
          "session steps", remaining_steps, flush=True)

    replay_hits = sorted(glob.glob(
        "/kaggle/input/**/kalia-prep-v2b/data/train.bin", recursive=True))
    assert replay_hits, "kalia-prep-v2b replay shard not attached"
    replay_bin = replay_hits[0]
    print("replay", replay_bin, flush=True)

    config = Path("/kaggle/working/n4-10b.yaml")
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
        "experiment": "N4-10b",
        "checkpoint": str(final),
        "data": relpath,
        "data_revision": data_revision,
        "data_sha256": data_hashes,
        "start_step": start_step,
        "final_step": int(ck.get("step", -1)),
        "start_tokens": start_tokens,
        "final_tokens": int(ck.get("tokens", -1)),
        "target_total_tokens": TARGET_TOTAL_TOKENS,
        "target_update_tokens": TARGET_TOKENS,
        "session_end_tokens": session_end,
        "world": world,
        "max_minutes": MAX_MINUTES,
        "replay_bin": replay_bin,
    }
    Path("/kaggle/working/n4_10b_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2, sort_keys=True), flush=True)

    from huggingface_hub import HfApi
    api = HfApi(token=token)
    api.create_repo(HF_RUN, private=True, exist_ok=True)
    api.upload_file(path_or_fileobj="/kaggle/working/n4_10b_manifest.json",
                    path_in_repo="evals/N4_10b_manifest.json", repo_id=HF_RUN)
    print("uploaded N4 10B manifest", flush=True)


if __name__ == "__main__":
    main()
