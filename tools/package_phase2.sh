#!/bin/bash
set -eu
mkdir -p "$1"
cp docs/results/x64-phase2/kernel.json "$1/kernel-metadata.json"
{
echo 'import tempfile, hashlib, sys, time, os, json
from pathlib import Path
inp=Path("/kaggle/input")
if not inp.is_dir() or not __debug__: raise RuntimeError("Kaggle only")
tmp=tempfile.TemporaryDirectory()
sys.path.insert(0,tmp.name)'
printf "Path(tmp.name,'model.py').write_text(r'''"
cat model.py
printf "''')\n"
for item in "BASE x64-phase1/phase1" "PILOT x64-stage5-mix/pilot-summary" "CUR x64-phase1c/curriculum"; do
  printf "%s=json.loads(r'''" "${item%% *}"
  cat "docs/results/${item#* }.json"
  printf "''')\n"
done
cat tools/phase2_gpu.py
} > "$1/run.py"
