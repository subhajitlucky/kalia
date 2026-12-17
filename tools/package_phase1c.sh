#!/bin/bash
set -eu
mkdir -p "$1"
cp docs/results/x64-phase1c/kernel.json "$1/kernel-metadata.json"
{
echo 'import sys,tempfile,json,os,hashlib,time
from pathlib import Path
inp=Path("/kaggle/input")
if not inp.is_dir() or list(Path("/dev").glob("nvidia*")) or not __debug__: raise RuntimeError("Kaggle CPU only")
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
tmp=tempfile.TemporaryDirectory()
sys.path.insert(0,tmp.name)'
for m in phase1c_ac phase1c_bh phase1c_de phase1c_fg; do
  printf "Path(tmp.name,'$m.py').write_text(r'''"
  cat "tools/$m.py"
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
embed_manifest PRIOR docs/results/x64-phase1b/diagnosis.json
sed -n '/^powers=/,/^def exclusions/{ /^def exclusions/!p; }' tools/english_math.py
sed -n '/^def sha(/,/^log(.checking X64/{ /^log(.checking X64/!p; }' tools/phase1_cpu.py
cat tools/phase1c_build.py
} > "$1/build.py"
