"""Kaggle CPU: generate the 9 x 1B-token shards for the N4 10B corpus.

Reuses the v2 compositional generator from the code dataset, writes one
uint16 shard at a time, uploads it to HF, and deletes the local copy. Existing
shards are skipped, so the kernel can be rerun after a timeout or crash.

The existing v2/train.bin (900M tokens) is shard 0 for the 1B pilot. These
shards are the math/code supply for the 10B run.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import random
import shutil
import sys
from pathlib import Path

HF_REPO = "kalia-lm/kalia-n4-data"
PREFIX = "v3"
SHARD_INDICES = list(range(1, 10))
SHARD_TOKENS = 1_000_000_000


def find_code_root() -> Path:
    hits = sorted(Path("/kaggle/input").glob("**/tools/kalia_n4_data_v2_kernel.py"))
    preferred = [p for p in hits if "/kalia-code-dev/" in str(p)]
    assert preferred, f"kalia-code-dev with v2 generator not attached: {hits}"
    return preferred[0].parent.parent


def find_token() -> str:
    token = os.environ.get("HF_TOKEN")
    if token:
        return token
    for p in sorted(Path("/kaggle/input").glob("**/token.txt")):
        if "kalia-hf-token" in str(p):
            return p.read_text().strip()
    raise SystemExit("HF token unavailable")


def load_v2(code_root: Path):
    path = code_root / "tools" / "kalia_n4_data_v2_kernel.py"
    spec = importlib.util.spec_from_file_location("kalia_n4_v2", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def build_shard(n4, path: Path, target: int, seed: int, enc) -> int:
    rng = random.Random(seed)

    def tokens():
        while True:
            text, _, _, _ = n4.make_example(rng, "train")
            yield n4.encode_text(enc, text)

    return n4.write_tokens(path, tokens(), target)


def main() -> None:
    token = find_token()
    os.environ["HF_TOKEN"] = token
    code_root = find_code_root()
    print("code root", code_root, flush=True)
    n4 = load_v2(code_root)
    try:
        import tiktoken
    except ImportError:
        import subprocess
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tiktoken"],
                       check=True)
        import tiktoken
    enc = tiktoken.get_encoding("gpt2")

    from huggingface_hub import HfApi
    api = HfApi(token=token)
    api.create_repo(HF_REPO, repo_type="dataset", private=True, exist_ok=True)

    out_dir = Path("/kaggle/working/shards")
    out_dir.mkdir(parents=True, exist_ok=True)
    for idx in SHARD_INDICES:
        remote = f"{PREFIX}/shard_{idx:02d}.bin"
        if api.file_exists(repo_id=HF_REPO, filename=remote, repo_type="dataset"):
            print("skip existing", remote, flush=True)
            continue
        path = out_dir / f"shard_{idx:02d}.bin"
        seed = 2026 + idx * 1000
        print("building shard", idx, "seed", seed, "tokens", SHARD_TOKENS, flush=True)
        n = build_shard(n4, path, SHARD_TOKENS, seed, enc)
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
        manifest = {
            "experiment": "N4-data-v3-shard",
            "shard_index": idx,
            "train_tokens": int(n),
            "seed": seed,
            "tokenizer": "gpt2",
            "sha256": digest.hexdigest(),
            "families": [f.__name__ for f in n4.TRAIN_FAMILIES],
        }
        man_path = out_dir / f"shard_{idx:02d}.manifest.json"
        man_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        print(json.dumps(manifest, indent=2, sort_keys=True), flush=True)
        print("uploading", remote, flush=True)
        api.upload_file(path_or_fileobj=str(path), path_in_repo=remote,
                        repo_id=HF_REPO, repo_type="dataset")
        api.upload_file(path_or_fileobj=str(man_path),
                        path_in_repo=f"{PREFIX}/shard_{idx:02d}.manifest.json",
                        repo_id=HF_REPO, repo_type="dataset")
        path.unlink(missing_ok=True)
        shutil.rmtree(out_dir / "cache", ignore_errors=True)
        print("done shard", idx, flush=True)

    print("all shards complete", flush=True)


if __name__ == "__main__":
    main()
