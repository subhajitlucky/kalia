#!/bin/bash
set -eu
mkdir -p "$1"
cp docs/results/corrected-9task/kernel.json "$1/kernel-metadata.json"
{
echo 'import os, sys, json, hashlib, subprocess, time, statistics
from pathlib import Path
import torch
inp=Path("/kaggle/input")
if not inp.is_dir() or not __debug__: raise RuntimeError("Kaggle only")
ROOT=Path("/kaggle/working")
CODE=ROOT/"code"
CODE.mkdir(parents=True, exist_ok=True)'
for f in model.py data.py eval_reversibility.py kalia_lm.py eval_bench.py; do
  printf "Path('/kaggle/working/code/$f').write_text(r'''"
  cat "$f"
  printf "''')\n"
done
cat tools/corrected_9task_eval_kernel.py
} > "$1/run.py"
