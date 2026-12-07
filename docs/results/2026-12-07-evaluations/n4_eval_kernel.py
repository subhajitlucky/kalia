"""Kaggle GPU: N4 direct in-model math evaluation, base vs N4.

Evaluates the X64 base and the N4 checkpoint on 600 basic and 400 exploratory
held-out problems. The model generates text without tools. The scorer extracts
the answer from that text using the registered answer pattern.

Numerics: fp32 weights with bf16 autocast. The v1 run cast the whole model to
fp16 and produced word salad in both arms; those artifacts are archived under
``evals/invalid_v1_fp16/``.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import urllib.request
import sys
from pathlib import Path

import torch

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

HF_BASE = "kalia-lm/kalia-v150-run"
HF_RUN = "kalia-lm/kalia-n4-run"
HF_DATA = "kalia-lm/kalia-n4-data"
REVISIONS = {
    "base": "1248370c1c42fed1d62c676123cc81ac6ba1b114",
    "n4": "8cb32b475159660e2cf317c1c9ea5965b66a0e71",
}
MAX_NEW = 96



def mounted(slug: str, relative: str, expected_hash: str) -> Path:
    matches = [
        p for p in Path("/kaggle/input").rglob(Path(relative).name)
        if slug in p.parts and str(p).endswith("/" + relative)
    ]
    if len(matches) != 1:
        raise SystemExit(f"Expected one mounted input {slug}/{relative}, found {len(matches)}")
    path = matches[0]
    with path.open("rb") as handle:
        if hashlib.file_digest(handle, "sha256").hexdigest() != expected_hash:
            raise SystemExit(f"Mounted input hash mismatch: {slug}/{relative}")
    print("verified input", slug, relative, flush=True)
    return path

def fetch_code(work: Path) -> None:
    for name, expected in {'model.py': '026b06d15e92e6d8427a5414527577ec98e1b1b09f315db1f1274609ae2a1d87', 'tools/analyze_n4_gate.py': '6e688e469f8b0517a4702faa0913d75abdc63352a8f8b89b1fcefbbd44565f9c'}.items():
        url = "https://raw.githubusercontent.com/subhajitlucky/kalia/9100de3579435d5a8f29ae43a8742921b1473b62/" + name
        with urllib.request.urlopen(url, timeout=45) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != expected:
            raise SystemExit(f"Wrong source hash: {name}")
        target = work / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


def main() -> None:
    import subprocess

    print("worker torch", torch.__version__, "build_cuda", torch.version.cuda,
          "cuda_available", torch.cuda.is_available(), flush=True)
    if torch.cuda.is_available():
        print("worker device", torch.cuda.get_device_name(),
              "capability", torch.cuda.get_device_capability(), flush=True)
    try:
        subprocess.run(["nvidia-smi", "-L"], check=False, timeout=15)
    except (OSError, subprocess.TimeoutExpired) as exc:
        print("worker nvidia-smi", type(exc).__name__, flush=True)
    if not torch.cuda.is_available():
        raise SystemExit("N4 needs a CUDA accelerator")
    native_bf16 = torch.cuda.get_device_capability()[0] >= 8 and torch.cuda.is_bf16_supported()
    inference = "fp32_weights+bf16_autocast" if native_bf16 else "fp32_weights+fp32_cuda"
    print("N4 inference:", inference, flush=True)
    print("N4 accelerator:", torch.cuda.get_device_name(), flush=True)
    work = Path("/kaggle/working/kalia-code")
    fetch_code(work)
    sys.path.insert(0, str(work))
    from model import GPT, GPTConfig
    from tools.analyze_n4_gate import CHECKPOINTS, DATA_REVISION, EVAL_DATA, EVAL_PREFIX
    from tools.analyze_n4_gate import ROW_FILES, SET_SIZES, sha256_file

    basic = json.loads(mounted("kalia-n4-data-v2", "n4data-v2/eval_problems.json",
                               EVAL_DATA["v2/eval_problems.json"]).read_text())
    hard = json.loads(mounted("kalia-n4-hard", "n4hard/hard_eval.json",
                              EVAL_DATA["v4/hard_eval.json"]).read_text())
    if (len(basic), len(hard)) != (SET_SIZES["basic"], SET_SIZES["hard"]):
        raise SystemExit("Wrong N4 problem count")
    problems = ([{"set": "basic", **r} for r in basic]
                + [{"set": "hard", **r} for r in hard])
    print("eval problems", len(problems),
          "basic", len(basic), "hard", len(hard), flush=True)

    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    device = "cuda"
    probe_summary = {}

    def evaluate(name: str, repo: str) -> dict:
        source, relative = (
            ("kalia-n4-train-b", "n4out/ckpt.pt") if name == "n4"
            else ("kalia-x64-v150-full5", "out/ckpt.pt")
        )
        ckpt_path = mounted(source, relative, CHECKPOINTS[name])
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
                    device_type="cuda", dtype=torch.bfloat16, enabled=native_bf16):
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
            probe_summary.update(n=len(probe), hits=hits)
            print("numerics probe n4 format_rate", rate, flush=True)
            for s in samples:
                print("numerics probe sample", repr(s), flush=True)
            if rate < 0.5:
                diag = {"format_rate": rate, "n": len(probe), "dtype": inference, "samples": samples}
                p = Path("/kaggle/working/n4_eval/abort_diag.json")
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps(diag, indent=2) + "\n")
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
            "checkpoint": CHECKPOINTS[name],
            "step": int(payload.get("step", -1)),
            "n": n,
            "accuracy": sum(r["ok"] for r in rows) / n,
            "format_rate": sum(r["format_ok"] for r in rows) / n,
            "max_new": MAX_NEW,
            "inference": inference,
            "by_set": by_set,
            "by_family": by_family,
        }
        print(json.dumps(metrics, indent=2, sort_keys=True), flush=True)
        return {"metrics": metrics, "rows": rows}

    out = Path("/kaggle/working/n4-direct-v2")
    out.mkdir(parents=True, exist_ok=True)
    # N4 first so the numerics probe can abort before the base full run.
    for name, repo in (("n4", HF_RUN), ("base", HF_BASE)):
        result = evaluate(name, repo)
        for kind in ("results", "metrics"):
            data = result["rows" if kind == "results" else "metrics"]
            (out / f"N4_direct_{name}_{kind}.json").write_text(json.dumps(data, indent=2) + "\n")
        del result
        torch.cuda.empty_cache()
    manifest = {
        "schema": 2,
        "inference": inference,
        "numerics_probe": probe_summary,
        "checkpoints": CHECKPOINTS,
        "checkpoint_revisions": REVISIONS,
        "eval_data": EVAL_DATA,
        "eval_data_revision": DATA_REVISION,
        "accelerator": torch.cuda.get_device_name(),
        "torch_version": str(torch.__version__),
        "files": {name: sha256_file(out / name) for name in ROW_FILES},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print("saved N4 v2 report bundle to Kaggle output", flush=True)


if __name__ == "__main__":
    main()
