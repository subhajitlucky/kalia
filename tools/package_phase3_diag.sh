#!/bin/bash
set -eu
mkdir -p "$1"
cp docs/results/x64-phase3/diag-kernel.json "$1/kernel-metadata.json"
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
printf "CONFIRM=json.loads(r'''"
cat docs/results/x64-phase3/manifest.json
printf "''')\n"
cat tools/phase3_diag.py
} > "$1/diag.py"
