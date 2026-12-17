#!/bin/bash
set -eu
bash tools/package_english_math.sh "$1"
cp docs/results/x64-stage5-mix/build.json "$1/kernel-metadata.json"
sed -i '/^"""Private/,$d' "$1/build.py"
{
printf "EXACT=json.loads(r'''"
cat docs/results/x64-stage5-english/exact.json
printf "''')\n"
echo "import sys, tempfile, os, gzip, random, re, hashlib, multiprocessing as mp
from pathlib import Path
from collections import Counter, defaultdict
inp=Path('/kaggle/input')
if not inp.is_dir() or list(Path('/dev').glob('nvidia*')) or not __debug__: raise RuntimeError('Kaggle CPU only')
os.environ['OPENBLAS_NUM_THREADS']='1'
import numpy as np, tiktoken
work=tempfile.TemporaryDirectory()
sys.path.insert(0,work.name)"
for m in stage5e stage5f stage5g stage5i step5_text; do
  printf "Path(work.name,'$m.py').write_text(r'''"
  cat "tools/$m.py"
  printf "''')\n"
done
sed -n '/^powers=/,/^def norm/{ /^def norm/!p; }' tools/english_math.py
cat tools/stage5_mix.py
} >> "$1/build.py"
