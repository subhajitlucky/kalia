"""Kaggle CPU diagnostic: is the N4 eval failure dtype or checkpoint?

Loads the X64 base checkpoint with the exact code snapshot the eval used and
compares greedy generation in fp32 vs full fp16. One prompt forward and 24
tokens each; CPU only, no GPU quota, no training. This is a load/equivalence
check, not a model benchmark.
"""

from __future__ import annotations

import glob
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

HF_BASE = "kalia-lm/kalia-v150-run"
PROMPT = "The capital of France is"


def sh(cmd):
    print("+", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)


def find_token():
    token = os.environ.get("HF_TOKEN")
    if token:
        return token
    for p in sorted(glob.glob("/kaggle/input/**/token.txt", recursive=True)):
        if "kalia-hf-token" in p:
            return Path(p).read_text().strip()
    raise SystemExit("token unavailable")


def main():
    out = Path("/kaggle/working/diag")
    out.mkdir(parents=True, exist_ok=True)
    code_src = None
    for p in sorted(glob.glob("/kaggle/input/**/model.py", recursive=True)):
        if "kalia-code-dev" in p:
            code_src = Path(p).parent
            break
    assert code_src, "attach kalia-code-dev"
    code = out / "code"
    if code.exists():
        shutil.rmtree(code)
    shutil.copytree(code_src, code)
    print("code", code, flush=True)

    token = find_token()
    os.environ["HF_TOKEN"] = token
    from huggingface_hub import hf_hub_download
    ckpt = hf_hub_download(HF_BASE, "checkpoints/ckpt.pt", token=token,
                           local_dir="/kaggle/working/base")
    payload_path = Path("/kaggle/working/base/payload.json")
    import torch
    payload = torch.load(ckpt, map_location="cpu", weights_only=False)
    payload_path.write_text(json.dumps({
        "step": payload.get("step"),
        "tokens": payload.get("tokens"),
        "config": payload.get("config"),
        "n_keys": len(payload.get("model", {})),
        "first_keys": list(payload.get("model", {}))[:5],
    }, indent=2, default=str))
    print("payload", payload_path.read_text()[:1500], flush=True)

    worker = out / "worker.py"
    worker.write_text('''
import json, sys, torch
sys.path.insert(0, sys.argv[1])
from model import GPT, GPTConfig
import tiktoken
dtype = {"fp32": torch.float32, "fp16": torch.float16}[sys.argv[2]]
payload = torch.load(sys.argv[3], map_location="cpu", weights_only=False)
cfg = GPTConfig(**payload["config"]["model"])
model = GPT(cfg)
model.load_state_dict(payload["model"])
model = model.to(dtype).eval()
enc = tiktoken.get_encoding("gpt2")
ids = torch.tensor([enc.encode_ordinary(sys.argv[4])], dtype=torch.long)
with torch.inference_mode():
    logits, _ = model(ids)
    top = torch.topk(logits[0, -1].float(), 5).indices.tolist()
    out = model.generate(ids, max_new_tokens=24, temperature=1.0, top_k=1)
print(json.dumps({
    "dtype": sys.argv[2],
    "logits_absmax": float(logits.abs().max()),
    "logits_std": float(logits.float().std()),
    "nan": int(torch.isnan(logits).sum()),
    "top5": [enc.decode([t]) for t in top],
    "generated": enc.decode(out[0, ids.size(1):].tolist()),
}))
''')

    rows = []
    for dtype in ("fp32", "fp16"):
        p = subprocess.run([sys.executable, str(worker), str(code), dtype,
                            ckpt, PROMPT], text=True, capture_output=True)
        print("====", dtype, "exit", p.returncode, flush=True)
        print("stdout", p.stdout[-2000:], flush=True)
        print("stderr", p.stderr[-2000:], flush=True)
        rows.append({"dtype": dtype, "exit": p.returncode,
                     "stdout": p.stdout[-4000:], "stderr": p.stderr[-4000:]})
    (out / "diag.json").write_text(json.dumps(rows, indent=2) + "\n")

    from huggingface_hub import HfApi
    api = HfApi(token=token)
    api.create_repo("kalia-lm/kalia-n4-run", private=True, exist_ok=True)
    for f in (payload_path, out / "diag.json"):
        api.upload_file(path_or_fileobj=str(f),
                        path_in_repo=f"evals/diag_{f.name}",
                        repo_id="kalia-lm/kalia-n4-run")
    print("uploaded diagnostic", flush=True)


if __name__ == "__main__":
    main()
