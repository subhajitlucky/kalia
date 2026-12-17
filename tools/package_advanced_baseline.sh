#!/bin/bash
set -eu
mkdir -p "$1"
cp docs/results/kalia-advanced-v1/baseline-kernel.json "$1/kernel-metadata.json"
{
echo 'import sys,tempfile,json,os,hashlib,time
from pathlib import Path
inp=Path("/kaggle/input")
if not inp.is_dir() or list(Path("/dev").glob("nvidia*")) or not __debug__: raise RuntimeError("Kaggle CPU only")
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np, torch
tmp=tempfile.TemporaryDirectory()
sys.path.insert(0,tmp.name)'
printf "Path(tmp.name,'model.py').write_text(r'''"
cat model.py
printf "''')\n"
embed_manifest() {
  printf "%s=json.loads(r'''" "$1"
  cat "$2"
  printf "''')\n"
}
embed_manifest PHASE1 docs/results/x64-phase1/phase1.json
embed_manifest DATA docs/results/kalia-advanced-v1/manifest.json
cat tools/advanced_baseline_cpu.py
} > "$1/eval.py"
