#!/bin/bash
set -eu
mkdir -p "$1"
cp docs/results/x64-phase4/audit-kernel.json "$1/kernel-metadata.json"
{
echo 'import sys,tempfile,json,os,hashlib,time,random,re,math
from pathlib import Path
from collections import Counter
from fractions import Fraction as Q
inp=Path("/kaggle/input")
if not inp.is_dir() or list(Path("/dev").glob("nvidia*")) or not __debug__: raise RuntimeError("Kaggle CPU only")
os.environ["OPENBLAS_NUM_THREADS"]="1"
import numpy as np
import tiktoken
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
embed_manifest CUR docs/results/x64-phase1c/curriculum.json
embed_manifest META docs/results/x64-phase4/manifest.json
embed_manifest CONFIRM3 docs/results/x64-phase3/manifest.json
sed -n '/^powers=/,/^def exclusions/{ /^def exclusions/!p; }' tools/english_math.py
sed -n '/^def validate(m,k,q,y):/,/^    raise ValueError(m)/p' tools/phase1c_audit.py
cat tools/phase4_audit.py
} > "$1/audit.py"
