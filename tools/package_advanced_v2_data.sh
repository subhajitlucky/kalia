#!/bin/bash
set -eu
mkdir -p "$1"
cp docs/results/kalia-advanced-v2/data-kernel.json "$1/kernel-metadata.json"
{
echo 'import sys,tempfile,json,os,hashlib,time
from pathlib import Path
inp=Path("/kaggle/input")
if not inp.is_dir() or list(Path("/dev").glob("nvidia*")) or not __debug__: raise RuntimeError("Kaggle CPU only")
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
tmp=tempfile.TemporaryDirectory()
sys.path.insert(0,tmp.name)'
printf "ADV_MANIFEST=json.loads(r'''"
cat docs/results/kalia-advanced-v1/manifest.json
printf "''')\n"
cat tools/advanced_v2_build.py
} > "$1/build.py"
