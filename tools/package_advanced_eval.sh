#!/bin/bash
set -eu
mkdir -p "$1"
cp docs/results/kalia-advanced-v1/eval-kernel.json "$1/kernel-metadata.json"
{
echo 'import sys,tempfile,json,os,hashlib,time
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
embed_manifest() {
  printf "%s=json.loads(r'''" "$1"
  cat "$2"
  printf "''')\n"
}
embed_manifest DATA docs/results/kalia-advanced-v1/manifest.json
embed_manifest BASELINE docs/results/kalia-advanced-v1/baseline.json
embed_manifest PHASE1 docs/results/x64-phase1/phase1.json
embed_manifest CONFIRM3 docs/results/x64-phase3/manifest.json
embed_manifest CONFIRM4 docs/results/x64-phase4/manifest.json
cat tools/advanced_eval_gpu.py
} > "$1/run.py"
