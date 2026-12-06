"""Kaggle GPU: N4 direct in-model math evaluation, base vs N4.

Evaluates the clean base 150M and the N4-trained 150M on the same 600 held-out
problems. The model generates its own chain of thought and final answer; there
is no calculator, parser, retrieval, or external solver. Exact match is read
from the final "The answer is X." line.

Numerics: fp32 weights with bf16 autocast. The v1 run cast the whole model to
fp16 and produced word salad in both arms; those artifacts are archived under
``evals/invalid_v1_fp16/``.
"""

from __future__ import annotations

import glob
import json
import os
import re
import shutil
import sys
from pathlib import Path

import torch

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

HF_BASE = "kalia-lm/kalia-v150-run"
HF_RUN = "kalia-lm/kalia-n4-run"
HF_DATA = "kalia-lm/kalia-n4-data"
MAX_NEW = 96


def find_code_root() -> str:
    hits = sorted(glob.glob("/kaggle/input/**/model.py", recursive=True))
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


def main() -> None:
    token = find_token()
    os.environ["HF_TOKEN"] = token
    code_root = find_code_root()
    work = "/kaggle/working/kalia"
    if not os.path.exists(work):
        shutil.copytree(code_root, work)
    os.chdir(work)
    sys.path.insert(0, work)
    from model import GPT, GPTConfig
    from huggingface_hub import HfApi, hf_hub_download

    basic_path = hf_hub_download(HF_DATA, "v2/eval_problems.json",
                                 repo_type="dataset", token=token)
    hard_path = hf_hub_download(HF_DATA, "v4/hard_eval.json",
                                repo_type="dataset", token=token)
    basic = json.loads(Path(basic_path).read_text())
    hard = json.loads(Path(hard_path).read_text())
    problems = ([{"set": "basic", **r} for r in basic]
                + [{"set": "hard", **r} for r in hard])
    print("eval problems", len(problems),
          "basic", len(basic), "hard", len(hard), flush=True)

    base_ckpt = hf_hub_download(HF_BASE, "checkpoints/ckpt.pt", token=token,
                                local_dir="/kaggle/working/base")
    try:
        n4_ckpt = hf_hub_download(HF_RUN, "checkpoints/ckpt.pt", token=token,
                                  local_dir="/kaggle/working/n4")
    except Exception as exc:
        print("N4 checkpoint unavailable:", exc, flush=True)
        n4_ckpt = None

    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    assert device == "cuda", "N4 eval needs a GPU"
    print("device", device, flush=True)

    def evaluate(name: str, ckpt_path: str) -> dict:
        payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        cfg = GPTConfig(**payload["config"]["model"])
        model = GPT(cfg)
        model.load_state_dict(payload["model"])
        model = model.to(device).float().eval()
        print(name, "params", sum(p.numel() for p in model.parameters()),
              "step", payload.get("step"), flush=True)

        def generate(prompt: str) -> str:
            ids = torch.tensor([enc.encode_ordinary(prompt)], dtype=torch.long,
                               device=device)
            with torch.inference_mode(), torch.autocast(
                    device_type="cuda", dtype=torch.bfloat16):
                out = model.generate(ids, max_new_tokens=MAX_NEW,
                                     temperature=1.0, top_k=1)
            return enc.decode(out[0, ids.size(1):].tolist())

        # Numerics gate: full fp16 weights produced word salad in v1. The N4
        # arm was trained on this exact template, so a sane instrument must
        # format a clear majority of the first 25 problems. Abort before the
        # full 1,000-problem run if it does not.
        if name == "n4":
            probe = problems[:25]
            hits = 0
            samples = []
            for rec in probe:
                text = generate(f"Q: {rec['q']}\nA:")
                hit = re.search(r"The answer is\s*(-?\d+)", text) is not None
                hits += int(hit)
                if len(samples) < 5:
                    samples.append(text[:240])
            rate = hits / len(probe)
            print("numerics probe n4 format_rate", rate, flush=True)
            for s in samples:
                print("numerics probe sample", repr(s), flush=True)
            if rate < 0.5:
                diag = {"format_rate": rate, "n": len(probe),
                        "dtype": "fp32_weights+bf16_autocast",
                        "samples": samples}
                p = Path("/kaggle/working/n4_eval/abort_diag.json")
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps(diag, indent=2) + "\n")
                HfApi(token=token).upload_file(
                    path_or_fileobj=str(p),
                    path_in_repo="evals/N4_direct_V2_abort.diag.json",
                    repo_id=HF_RUN)
                raise SystemExit(
                    f"numerics probe failed: format_rate {rate:.2f} < 0.50")

        rows = []
        for i, rec in enumerate(problems):
            text = generate(f"Q: {rec['q']}\nA:")
            m = re.search(r"The answer is\s*(-?\d+)", text)
            pred = int(m.group(1)) if m else None
            rows.append({
                "set": rec["set"], "q": rec["q"], "gold": rec["gold"],
                "family": rec["family"], "pred": pred,
                "ok": pred == rec["gold"], "format_ok": m is not None,
                "raw": text,
            })
            if (i + 1) % 25 == 0:
                print(name, "evaluated", i + 1, "/", len(problems), flush=True)

        n = len(rows)
        by_family = {}
        by_set = {}
        for row in rows:
            fam = f"{row['set']}/{row['family']}"
            d = by_family.setdefault(fam, {"n": 0, "ok": 0})
            d["n"] += 1
            d["ok"] += int(row["ok"])
            s = by_set.setdefault(row["set"], {"n": 0, "ok": 0, "format": 0})
            s["n"] += 1
            s["ok"] += int(row["ok"])
            s["format"] += int(row["format_ok"])
        for d in by_family.values():
            d["acc"] = d["ok"] / d["n"]
        for d in by_set.values():
            d["acc"] = d["ok"] / d["n"]
            d["format_rate"] = d["format"] / d["n"]
        metrics = {
            "experiment": f"N4-direct-{name}",
            "checkpoint": ckpt_path,
            "step": int(payload.get("step", -1)),
            "n": n,
            "accuracy": sum(r["ok"] for r in rows) / n,
            "format_rate": sum(r["format_ok"] for r in rows) / n,
            "max_new": MAX_NEW,
            "inference": "fp32_weights+bf16_autocast",
            "by_set": by_set,
            "by_family": by_family,
        }
        print(json.dumps(metrics, indent=2, sort_keys=True), flush=True)
        return {"metrics": metrics, "rows": rows}

    out = Path("/kaggle/working/n4_eval")
    out.mkdir(parents=True, exist_ok=True)
    all_metrics = {}
    for name, path in (("base", base_ckpt), ("n4", n4_ckpt)):
        if path is None:
            continue
        result = evaluate(name, path)
        all_metrics[name] = result["metrics"]
        (out / f"{name}_results.json").write_text(
            json.dumps(result["rows"], indent=2) + "\n")
        (out / f"{name}_metrics.json").write_text(
            json.dumps(result["metrics"], indent=2, sort_keys=True) + "\n")
        del result
        torch.cuda.empty_cache()

    (out / "summary.json").write_text(
        json.dumps(all_metrics, indent=2, sort_keys=True) + "\n")
    print(json.dumps(all_metrics, indent=2, sort_keys=True), flush=True)

    api = HfApi(token=token)
    api.create_repo(HF_RUN, private=True, exist_ok=True)
    for name in ("summary.json", "base_metrics.json", "base_results.json",
                 "n4_metrics.json", "n4_results.json"):
        p = out / name
        if p.exists():
            api.upload_file(path_or_fileobj=str(p),
                            path_in_repo=f"evals/N4_direct_{name}",
                            repo_id=HF_RUN)
    print("uploaded N4 direct eval", flush=True)


if __name__ == "__main__":
    main()
