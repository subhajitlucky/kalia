#!/bin/bash
set -eu
mkdir -p "$1"
cp "docs/results/x64-phase1b/${2:-kernel}.json" "$1/kernel-metadata.json"
{
echo 'import sys,tempfile,json,os,hashlib,time
from pathlib import Path
inp=Path("/kaggle/input")
if not inp.is_dir() or list(Path("/dev").glob("nvidia*")) or not __debug__: raise RuntimeError("Kaggle CPU only")
os.environ["OPENBLAS_NUM_THREADS"]="1"
tmp=tempfile.TemporaryDirectory()
sys.path.insert(0,tmp.name)'
for m in model kv_cache; do
  printf "Path(tmp.name,'$m.py').write_text(r'''"
  cat "$m.py"
  printf "''')\n"
done
printf "BASE=json.loads(r'''"
cat docs/results/x64-phase1/phase1.json
printf "''')\n"
if [ "${2:-kernel}" = controls-kernel ]; then cat tools/phase1b_controls.py; else cat tools/phase1_tasks.py tools/phase1b.py; fi
} > "$1/study.py"
