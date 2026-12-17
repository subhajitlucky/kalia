#!/bin/bash
set -eu
mkdir -p "$1"
cp docs/results/x64-phase1/kernel.json "$1/kernel-metadata.json"
{
echo 'import sys,tempfile,json,os,hashlib,time
from pathlib import Path
inp=Path("/kaggle/input")
if not inp.is_dir() or list(Path("/dev").glob("nvidia*")) or not __debug__: raise RuntimeError("Kaggle CPU only")
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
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
embed_manifest BOOKS docs/results/x64-stage5/manifest.json
embed_manifest MM docs/results/x64-stage5-math/context.json
embed_manifest LEAN docs/results/x64-stage5-lean/strict/manifest.json
embed_manifest EXACT docs/results/x64-stage5-english/exact.json
embed_manifest MIX docs/results/x64-stage5-mix/report.json
embed_manifest PILOT docs/results/x64-stage5-mix/pilot-summary.json
sed -n '/^REV =/p; /^def download(/,/^def prepare(/{ /^def prepare(/!p; }' tools/train_150m_wide_session.py
sed -n '/^powers=/,/^def exclusions/{ /^def exclusions/!p; }' tools/english_math.py
cat tools/phase1_tasks.py tools/phase1_cpu.py
} > "$1/eval_cpu.py"
