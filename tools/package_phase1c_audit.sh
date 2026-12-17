#!/bin/bash
set -eu
mkdir -p "$1"
cp docs/results/x64-phase1c/audit-kernel.json "$1/kernel-metadata.json"
{
echo 'from pathlib import Path
import sys,tempfile,os,hashlib,json,time
inp=Path("/kaggle/input")
assert __debug__ and inp.is_dir() and not list(Path("/dev").glob("nvidia*"))
tmp=tempfile.TemporaryDirectory()
sys.path.insert(0,tmp.name)'
for m in phase1c_ac phase1c_bh phase1c_de phase1c_fg; do
  printf "Path(tmp.name,'$m.py').write_text(r'''"
  cat "tools/$m.py"
  printf "''')\n"
done
printf "META=json.loads(r'''"
cat docs/results/x64-phase1c/curriculum.json
printf "''')\n"
cat tools/phase1c_audit.py
} > "$1/audit.py"
