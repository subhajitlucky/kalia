#!/bin/bash
set -eu
mkdir -p "$1"
cp "${2:-docs/results/kalia-advanced-v2/gpu-kernel.json}" "$1/kernel-metadata.json"
{
echo 'import os, sys, json, hashlib, subprocess, time
from pathlib import Path
import yaml
ROOT = Path("/kaggle/working")
CODE = ROOT / "code"
CODE.mkdir(parents=True, exist_ok=True)
def put(name, text): (CODE / name).write_text(text)
MAX_MINUTES = 300'
for f in model.py data.py mixture.py optim.py crb_pairs.py intervention_pairs.py patha.py train.py; do
  printf "put('$f', r'''"
  cat "$f"
  printf "''')\n"
done
printf "put('config.yaml', r'''"
cat configs/kalia-v150-advanced-v2.yaml
printf "''')\n"
printf "put('advanced_manifest.json', r'''"
cat docs/results/kalia-advanced-v2/manifest.json
printf "''')\n"
cat tools/advanced_train_kernel.py
} > "$1/run.py"
