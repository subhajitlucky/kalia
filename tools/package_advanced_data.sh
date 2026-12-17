#!/bin/bash
set -eu
mkdir -p "$1"
cp docs/results/kalia-advanced-v1/data-kernel.json "$1/kernel-metadata.json"
{
echo 'import sys,tempfile,json,os,hashlib,time
from pathlib import Path
inp=Path("/kaggle/input")
if not inp.is_dir() or list(Path("/dev").glob("nvidia*")) or not __debug__: raise RuntimeError("Kaggle CPU only")
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
import tiktoken,requests,pyarrow.parquet as pq'
embed_manifest() {
  printf "%s=json.loads(r'''" "$1"
  cat "$2"
  printf "''')\n"
}
embed_manifest BOOKS docs/results/x64-stage5/manifest.json
embed_manifest MM docs/results/x64-stage5-math/context.json
embed_manifest LEAN docs/results/x64-stage5-lean/strict/manifest.json
embed_manifest EXACT docs/results/x64-stage5-english/exact.json
embed_manifest MIX docs/results/x64-stage5-mix/report.json
embed_manifest PHASE1 docs/results/x64-phase1/phase1.json
embed_manifest CUR docs/results/x64-phase1c/curriculum.json
embed_manifest CONFIRM3 docs/results/x64-phase3/manifest.json
embed_manifest PHASE4 docs/results/x64-phase4/manifest.json
cat tools/advanced_v1_build.py
} > "$1/build.py"
