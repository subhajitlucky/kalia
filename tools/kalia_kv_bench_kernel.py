"""Kaggle CPU: correctness and speed gate for KALIA's incremental KV cache.

Loads the real 58M and 150M checkpoints, compares cached against uncached
logits, then times both paths at the shapes the server actually serves. No GPU
quota, no training, no laptop model run.

Gate:
  * prefill and 32 teacher-forced decode steps: max logit diff < 1e-4
  * greedy 48-token continuation token-identical
  * prompt 128 + 256 new tokens: cached at least 2x faster
  * prompt 128 + 32 new tokens: cached no more than 10% slower
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import torch

COMMIT = "0a372aa9f9208d45193b83a112bd49ec851be63f"
ROOT = Path("/kaggle/working/kalia")
OUT = Path("/kaggle/working/kv_bench.json")

CASES = [
    (16, 32),
    (128, 32),
    (128, 128),
    (128, 256),
    (512, 128),
]
DECODE_STEPS = 32
GREEDY_TOKENS = 48


def sh(cmd: list[str]) -> None:
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def hf_token() -> str:
    for path in sorted(Path("/kaggle/input").glob("**/token.txt")):
        if "kalia-hf-token" in str(path):
            return path.read_text().strip()
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF token unavailable")
    return token


def make_cache(model, prompt_len: int, new_tokens: int):
    from kv_cache import KVCache

    cfg = model.cfg
    max_len = min(cfg.context_len, prompt_len + new_tokens)
    return KVCache(
        n_layer=cfg.n_layer,
        batch=1,
        n_kv_head=cfg.n_kv_head or cfg.n_head,
        head_dim=cfg.n_embd // cfg.n_head,
        max_len=max_len,
        dtype=next(model.parameters()).dtype,
        device=torch.device("cpu"),
    )


def prefill_diff(model, ids):
    import torch

    with torch.no_grad():
        full, _ = model(ids)
        cache = make_cache(model, ids.size(1), 1)
        cached = model.forward_with_cache(ids, cache)
    return float((full - cached).abs().max()), cache


def decode_diff(model, ids, extra):
    import torch

    with torch.no_grad():
        cache = make_cache(model, ids.size(1), extra.size(1))
        model.forward_with_cache(ids, cache)
        seq = ids
        biggest = 0.0
        matches = 0
        for index in range(extra.size(1)):
            token = extra[:, index:index + 1]
            seq = torch.cat((seq, token), dim=1)
            full, _ = model(seq)
            step = model.forward_with_cache(token, cache)
            biggest = max(
                biggest, float((full[:, -1] - step[:, -1]).abs().max())
            )
            if int(full[:, -1].argmax()) == int(step[:, -1].argmax()):
                matches += 1
    return biggest, matches


def greedy_cached(model, prompt_ids, new_tokens):
    """Return the sampled ids from the cached path, without decoding text."""
    generated: list[int] = []
    with torch.no_grad():
        cache = make_cache(model, prompt_ids.size(1), new_tokens)
        logits = model.forward_with_cache(prompt_ids, cache)
        for index in range(new_tokens):
            token = int(logits[:, -1, :].argmax())
            generated.append(token)
            if index + 1 == new_tokens:
                break
            logits = model.forward_with_cache(
                torch.tensor([[token]], dtype=torch.long), cache
            )
    return generated


def greedy_recompute(model, prompt_ids, new_tokens):
    """Return the sampled ids from the current full-recompute path."""
    generated: list[int] = []
    with torch.no_grad():
        idx = prompt_ids
        for _ in range(new_tokens):
            logits, _ = model(idx[:, -model.cfg.context_len:])
            token = int(logits[:, -1, :].argmax())
            generated.append(token)
            idx = torch.cat(
                (
                    idx,
                    torch.tensor([[token]], dtype=torch.long),
                ),
                dim=1,
            )
    return generated


def time_uncached(model, prompt_ids, new_tokens):
    import torch

    started = time.perf_counter()
    with torch.no_grad():
        idx = prompt_ids
        for _ in range(new_tokens):
            logits, _ = model(idx[:, -model.cfg.context_len:])
            token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            idx = torch.cat((idx, token), dim=1)
    return time.perf_counter() - started


def time_cached(model, prompt_ids, new_tokens):
    import torch

    cache = make_cache(model, prompt_ids.size(1), new_tokens)
    started = time.perf_counter()
    with torch.no_grad():
        logits = model.forward_with_cache(prompt_ids, cache)
        for _ in range(new_tokens - 1):
            token = logits[:, -1, :].argmax(dim=-1, keepdim=True)
            logits = model.forward_with_cache(token, cache)
    return time.perf_counter() - started


def main() -> None:
    sh([
        sys.executable, "-m", "pip", "install", "-q", "tiktoken>=0.7",
        "huggingface_hub>=0.23", "safetensors>=0.4",
    ])

    if ROOT.exists():
        sh(["rm", "-rf", str(ROOT)])
    sh(["git", "init", str(ROOT)])
    sh(["git", "-C", str(ROOT), "remote", "add", "origin",
        "https://github.com/subhajitlucky/kalia.git"])
    sh(["git", "-C", str(ROOT), "fetch", "--depth", "1", "origin", COMMIT])
    sh(["git", "-C", str(ROOT), "checkout", "FETCH_HEAD"])
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))

    torch.set_num_threads(os.cpu_count() or 1)
    torch.manual_seed(1234)

    from serve_kalia import DEFAULT_SPECS, load_engine

    token = hf_token()
    os.environ["HF_TOKEN"] = token
    device = torch.device("cpu")
    dtype = torch.float32
    report: dict = {
        "experiment": "kalia-kv-bench",
        "commit": COMMIT,
        "torch": torch.__version__,
        "cpu_count": os.cpu_count(),
        "threads": torch.get_num_threads(),
        "decode_steps": DECODE_STEPS,
        "greedy_tokens": GREEDY_TOKENS,
        "cases": [{"prompt": p, "new": n} for p, n in CASES],
        "models": {},
    }

    for model_id in ("kalia-v031", "kalia-v150"):
        print(f"\n=== {model_id} ===", flush=True)
        started = time.perf_counter()
        engine = load_engine(
            DEFAULT_SPECS[model_id],
            device=device,
            dtype=dtype,
            hf_token=token,
        )
        model = engine.model
        load_seconds = time.perf_counter() - started
        print(f"loaded in {load_seconds:.1f}s", flush=True)

        prompt = torch.randint(0, 50_000, (1, 512), dtype=torch.long)
        extra = torch.randint(0, 50_000, (1, DECODE_STEPS), dtype=torch.long)

        prefill_max, cache = prefill_diff(model, prompt[:, :128])
        decode_max, matches = decode_diff(
            model, prompt[:, :128], extra
        )
        greedy_uncached = greedy_recompute(
            model, prompt[:, :128], GREEDY_TOKENS
        )
        greedy_cached_ids = greedy_cached(
            model, prompt[:, :128], GREEDY_TOKENS
        )

        entry: dict = {
            "parameters": engine.parameter_count,
            "load_seconds": round(load_seconds, 2),
            "prefill_max_abs_diff": prefill_max,
            "decode_max_abs_diff": decode_max,
            "decode_argmax_matches": f"{matches}/{DECODE_STEPS}",
            "greedy_match": greedy_uncached == greedy_cached_ids,
            "cache_mb_1024": round(
                2
                * model.cfg.n_layer
                * (model.cfg.n_kv_head or model.cfg.n_head)
                * (model.cfg.n_embd // model.cfg.n_head)
                * model.cfg.context_len
                * 4
                / 1e6,
                2,
            ),
            "speed": [],
        }

        # Warm up the allocator and the SDPA kernel once.
        time_uncached(model, prompt[:, :16], 4)
        time_cached(model, prompt[:, :16], 4)

        for prompt_len, new_tokens in CASES:
            ids = prompt[:, :prompt_len]
            uncached = time_uncached(model, ids, new_tokens)
            cached = time_cached(model, ids, new_tokens)
            speedup = uncached / cached if cached else 0.0
            entry["speed"].append({
                "prompt": prompt_len,
                "new": new_tokens,
                "uncached_s": round(uncached, 3),
                "cached_s": round(cached, 3),
                "speedup": round(speedup, 2),
            })
            print(
                f"{prompt_len:4d} + {new_tokens:3d}: "
                f"uncached {uncached:6.2f}s  cached {cached:6.2f}s  "
                f"{speedup:4.2f}x",
                flush=True,
            )

        report["models"][model_id] = entry

    def speed_at(model_id: str, prompt_len: int, new_tokens: int) -> float:
        for row in report["models"][model_id]["speed"]:
            if row["prompt"] == prompt_len and row["new"] == new_tokens:
                return row["speedup"]
        return 0.0

    checks = {}
    for model_id, entry in report["models"].items():
        checks[model_id] = {
            "prefill_exact": entry["prefill_max_abs_diff"] < 1e-4,
            "decode_exact": entry["decode_max_abs_diff"] < 1e-4,
            "decode_argmax": entry["decode_argmax_matches"]
            == f"{DECODE_STEPS}/{DECODE_STEPS}",
            "greedy_match": entry["greedy_match"],
            "fast_256": speed_at(model_id, 128, 256) >= 2.0,
            "not_slower_32": speed_at(model_id, 128, 32) >= 0.9,
        }
    report["checks"] = checks
    report["gate_pass"] = all(all(row.values()) for row in checks.values())
    OUT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print("\n" + json.dumps(report, indent=2, sort_keys=True), flush=True)
    if not report["gate_pass"]:
        raise SystemExit("KV cache gate failed")


if __name__ == "__main__":
    main()
