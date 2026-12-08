"""Kaggle GPU: N4 direct in-model math evaluation, base vs N4.

Evaluates the X64 base and the N4 checkpoint on 600 basic and 400 exploratory
held-out problems. The model generates text without tools. The scorer extracts
the answer from that text using the registered answer pattern.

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
from tempfile import TemporaryDirectory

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


def parse_answer(text: str) -> int | None:
    first_response = text.split("<|endoftext|>", 1)[0]
    match = re.search(r"The answer is\s*(-?\d+)", first_response)
    return int(match.group(1)) if match else None


def find_code_root() -> str:
    hits = sorted(glob.glob("/kaggle/input/**/model.py", recursive=True))
    preferred = [p for p in hits if "/kalia-code-dev/" in p]
    assert preferred, f"kalia-code-dev not attached: {hits}"
    return os.path.dirname(preferred[0])


def require_token(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        from kaggle_secrets import UserSecretsClient

        value = UserSecretsClient().get_secret(name)
    if not value or not value.strip():
        raise SystemExit(f"Attach {name} from Kaggle Secrets before launching this kernel")
    return value.strip()


def main() -> None:
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("N4 v2 needs a CUDA accelerator with native BF16 (use L4)")
    if torch.cuda.get_device_capability()[0] < 8:
        raise SystemExit("N4 v2 needs a CUDA accelerator with native BF16 (use L4)")
    read_token = require_token("HF_READ_TOKEN")
    write_token = require_token("HF_WRITE_TOKEN")
    code_root = find_code_root()
    work = "/kaggle/working/kalia"
    if not os.path.exists(work):
        shutil.copytree(code_root, work)
    os.chdir(work)
    sys.path.insert(0, work)
    from model import GPT, GPTConfig
    from huggingface_hub import HfApi, hf_hub_download
    from tools.analyze_n4_gate import CHECKPOINTS, DATA_REVISION, EVAL_DATA, INFERENCE
    from tools.analyze_n4_gate import ROW_FILES, SET_SIZES, sha256_file

    datasets = []
    for name, expected_hash in EVAL_DATA.items():
        path = Path(hf_hub_download(
            HF_DATA, name, repo_type="dataset", revision=DATA_REVISION, token=read_token,
        ))
        if sha256_file(path) != expected_hash:
            raise SystemExit(f"Wrong evaluation data file: {name}")
        datasets.append(json.loads(path.read_text()))
    basic, hard = datasets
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
        ckpt_path = Path(hf_hub_download(
            repo, "checkpoints/ckpt.pt", revision=REVISIONS[name], token=read_token,
            local_dir=f"/kaggle/working/{name}",
        ))
        if sha256_file(ckpt_path) != CHECKPOINTS[name]:
            raise SystemExit(f"{name} checkpoint hash does not match the registered arm")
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
                generated = []
                for _ in range(MAX_NEW):
                    logits, _ = model(ids[:, -model.cfg.context_len:])
                    token = int(logits[0, -1].argmax())
                    if token == enc.eot_token:
                        break
                    generated.append(token)
                    ids = torch.cat((ids, torch.tensor([[token]], device=device)), dim=1)
            return enc.decode(generated)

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
                hit = parse_answer(text) is not None
                hits += int(hit)
                if len(samples) < 5:
                    samples.append(text[:240])
            rate = hits / len(probe)
            probe_summary.update(n=len(probe), hits=hits)
            print("numerics probe n4 format_rate", rate, flush=True)
            for s in samples:
                print("numerics probe sample", repr(s), flush=True)
            if rate < 0.5:
                diag = {"format_rate": rate, "n": len(probe), "dtype": INFERENCE, "samples": samples}
                p = Path("/kaggle/working/n4_eval/abort_diag.json")
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_text(json.dumps(diag, indent=2) + "\n")
                raise SystemExit(
                    f"numerics probe failed: format_rate {rate:.2f} < 0.50")

        rows = []
        for i, rec in enumerate(problems):
            text = generate(f"Q: {rec['q']}\nA:")
            pred = parse_answer(text)
            rows.append({
                "set": rec["set"], "q": rec["q"], "gold": rec["gold"],
                "family": rec["family"], "pred": pred,
                "ok": pred == rec["gold"], "format_ok": pred is not None,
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
            "inference": INFERENCE + "+eos_stop",
            "by_set": by_set,
            "by_family": by_family,
        }
        print(json.dumps(metrics, indent=2, sort_keys=True), flush=True)
        return {"metrics": metrics, "rows": rows}

    with TemporaryDirectory(prefix="n4-direct-v2-", dir="/kaggle/working") as staging:
        out = Path(staging)
        # N4 first so the numerics probe can abort before the base full run.
        for name, repo in (("n4", HF_RUN), ("base", HF_BASE)):
            result = evaluate(name, repo)
            for kind in ("results", "metrics"):
                data = result["rows" if kind == "results" else "metrics"]
                (out / f"N4_direct_{name}_{kind}.json").write_text(json.dumps(data, indent=2) + "\n")
            del result
            torch.cuda.empty_cache()

        manifest = {
            "schema": 3,
            "inference": INFERENCE + "+eos_stop",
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
        commit = HfApi(token=write_token).upload_folder(
            repo_id=HF_RUN, folder_path=out, path_in_repo="evals/n4-direct-eos-v3",
            commit_message="Publish EOS-stopped N4 diagnostic evaluation",
        )
        print("uploaded N4 direct eval:", commit.oid, flush=True)


if __name__ == "__main__":
    main()
