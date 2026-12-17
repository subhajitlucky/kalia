"""Continue the wide geometry pilot on Kaggle T4s for a time-boxed session."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np
import pyarrow.parquet as pq
import requests
import torch
import yaml
from tokenizers import Tokenizer

from model import GPT, GPTConfig

ROOT = Path(__file__).resolve().parents[1]
REV = "b08601e04326c79dfdd32d625aee71d232d685c3"
SHARDS = {
    "train-00000-of-00002": "74da360f23826045b3e6ac6375411fdb15f003030aa74f2596ed08b857cb9212",
    "train-00001-of-00002": "ba090ac30dbf5461e8dcbdd1a1b8e6f3cf9c2c756d64f0c1220450acd514f720",
    "validation-00000-of-00001": "204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c",
}


def download(name, digest, path):
    url = f"https://huggingface.co/datasets/Salesforce/wikitext/resolve/{REV}/wikitext-103-raw-v1/{name}.parquet"
    for attempt in range(3):
        try:
            with requests.get(url, timeout=(15, 90), stream=True) as r:
                r.raise_for_status()
                checksum = hashlib.sha256()
                with path.open("wb") as f:
                    for chunk in r.iter_content(1024 * 1024):
                        f.write(chunk)
                        checksum.update(chunk)
            if checksum.hexdigest() != digest:
                raise ValueError(f"Incorrect digest for {name}")
            return
        except (requests.RequestException, ValueError):
            if attempt == 2:
                raise
            time.sleep(2 ** attempt)


def prepare(folder):
    tok = Tokenizer.from_file(str(ROOT / "docs/results/ktok-v0/ktok_32k.json"))
    for name, digest in SHARDS.items():
        print("Preparing", name, flush=True)
        path = folder / "source.parquet"
        download(name, digest, path)
        parquet = pq.ParquetFile(path)
        if name.startswith("train"):
            with (folder / "train.bin").open("ab") as f:
                for batch in parquet.iter_batches(batch_size=512, columns=["text"]):
                    rows = batch.column(0).to_pylist()
                    for encoded in tok.encode_batch(rows):
                        np.asarray(encoded.ids, dtype=np.uint16).tofile(f)
        else:
            text = "".join(parquet.read(columns=["text"]).column(0).to_pylist())
            np.asarray(tok.encode(text).ids, dtype=np.uint16).tofile(folder / "val.bin")


@torch.inference_mode()
def score(checkpoint, folder):
    model = GPT(GPTConfig(**checkpoint["config"]["model"])).cuda().eval()
    model.load_state_dict(checkpoint["model"])
    tokens = np.fromfile(folder / "val.bin", dtype=np.uint16)
    length = model.cfg.context_len
    losses = []
    with torch.autocast("cuda", dtype=torch.float16):
        for start in np.linspace(0, len(tokens)-length-1, 20, dtype=int):
            x = torch.tensor(tokens[start:start+length+1].astype(np.int64), device="cuda")[None]
            losses.append(model(x[:, :-1], x[:, 1:])[1].item())
    return float(np.mean(losses))


def main():
    start = time.monotonic()
    assert torch.cuda.device_count() == 2, "Expected two T4s"
    weights, = Path("/kaggle/input").rglob("wide.pt")
    pilot = json.loads(weights.with_name("wide.json").read_text())
    out = Path("/kaggle/working/wide-continuation")
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        prepare(folder)
        checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
        config = yaml.safe_load((ROOT / "configs/kalia-150m-wide.yaml").read_text())
        assert checkpoint["config"]["model"] == config["model"] == pilot["config"]["model"]
        initial = score(checkpoint, folder)
        expected = np.mean(pilot["validation"]["100"])
        if abs(initial - expected) > .01:
            raise RuntimeError(f"Pilot validation mismatch: {initial} vs {expected}")
        checkpoint.update(step=100, tokens=pilot["tokens"])
        seed = folder / "seed.pt"
        torch.save(checkpoint, seed)
        del checkpoint
        torch.cuda.empty_cache()
        config["train"].update(learning_rate=.0003, warmup_steps=100, max_steps=6500,
                               update_budget=40000, rewarm=True, micro_batch_size=2,
                               grad_accum_steps=4, eval_interval=500, eval_steps=4,
                               checkpoint_interval_minutes=20, seed=1411)
        cfg = out / "config.yaml"
        cfg.write_text(yaml.safe_dump(config))
        minutes = min(310, int(322-(time.monotonic()-start)/60))
        if minutes < 300:
            raise RuntimeError("Setup consumed the five-hour training budget")
        manifest = dict(initial_loss=initial, train_minutes=minutes, revision=REV,
                        hashes=SHARDS, train_corpus_tokens=(folder/"train.bin").stat().st_size//2,
                        initial_tokens=pilot["tokens"], source="subhajitlucky/kalia-150m-geometry-pilot/v1")
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
        print("Ready:", manifest, flush=True)
        subprocess.run([sys.executable, "-m", "torch.distributed.run", "--standalone",
                        "--nproc-per-node=2", str(ROOT/"train.py"), "--config", str(cfg),
                        "--resume-from", str(seed), "--data-dir", str(folder),
                        "--out-dir", str(out), "--max-minutes", str(minutes)], check=True)
        final = torch.load(out/"ckpt.pt", map_location="cpu", weights_only=False)
        report = dict(final_step=final["step"], total_tokens=final["tokens"],
                      new_tokens=final["tokens"]-pilot["tokens"], initial_loss=initial,
                      final_loss=score(final, folder))
        (out/"result.json").write_text(json.dumps(report, indent=2))
        print(report, flush=True)


if __name__ == "__main__":
    main()
