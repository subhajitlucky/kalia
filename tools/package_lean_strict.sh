#!/bin/bash
set -eu
mkdir -p "$1"
cat > "$1/kernel-metadata.json" <<'JSON'
{"id":"subhajitlucky/kalia-lean-strict-cpu","title":"Kalia Lean Strict CPU","code_file":"strict.py","language":"python","kernel_type":"script","is_private":true,"enable_gpu":false,"enable_tpu":false,"enable_internet":false,"dataset_sources":["subhajitlucky/kalia-lean-cpu-inputs"],"kernel_sources":["subhajitlucky/kalia-lean-proof-cpu"],"competition_sources":[],"model_sources":[]}
JSON
{
echo 'import json'
printf 'PINNED = '
cat docs/results/x64-stage5-lean/build-v4.json
echo
cat tools/lean_strict.py
sed -n '/^def mask(/,/^def extract(/{ /^def extract(/!p; }' tools/step5_lean_data.py
sed -e '/^def replay/i check = require\nrows = strict_build(train, manifest, rows)' \
    -e '/^    if i == 40:/,+1d' \
    -e '/^    start = row/i\    clean = mask("\\n".join(lines)).split("\\n")' \
    -e 's/prefix = lines\[start\]/prefix = clean[start]/' \
    -e 's/not lines\[end\].split("--",1)\[0\].strip()/not clean[end].strip()/' \
    -e 's/part.strip() in lines\[end\]/part.strip() in clean[end]/' \
    -e '/^    print(i, row/i\    ok = ok and bool(log.strip()) and set(log.strip().splitlines()) <= {"no axioms","propext","quot.sound","classical.choice"}' \
    -e 's/\[(40, rows\[39\])\] if "--retry40" in sys.argv else //' tools/lean_review_cpu.py
} > "$1/strict.py"
