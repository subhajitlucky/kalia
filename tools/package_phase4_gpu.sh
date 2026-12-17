#!/bin/bash
set -eu
mkdir -p "$1"
cp docs/results/x64-phase4/gpu-kernel.json "$1/kernel-metadata.json"
{
echo 'import tempfile, hashlib, sys, time, os, json
from pathlib import Path
inp=Path("/kaggle/input")
if not inp.is_dir() or not __debug__: raise RuntimeError("Kaggle only")
tmp=tempfile.TemporaryDirectory()
sys.path.insert(0,tmp.name)'
for m in model kv_cache; do
  printf "Path(tmp.name,'$m.py').write_text(r'''"
  cat "$m.py"
  printf "''')\n"
done
for m in phase1c_ac phase1c_bh phase1c_de phase1c_fg; do
  printf "Path(tmp.name,'$m.py').write_text(r'''"
  cat "tools/$m.py"
  printf "''')\n"
done
for item in "BASE x64-phase1/phase1" "PILOT x64-stage5-mix/pilot-summary" "CUR x64-phase1c/curriculum" "CONFIRM x64-phase4/manifest"; do
  printf "%s=json.loads(r'''" "${item%% *}"
  cat "docs/results/${item#* }.json"
  printf "''')\n"
done
cat tools/phase4_gpu.py
} > "$1/run.py"
