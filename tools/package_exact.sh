#!/bin/bash
set -eu
bash tools/package_english_math.sh "$1"
cp docs/results/x64-stage5-english/exact-kernel.json "$1/kernel-metadata.json"
sed -i '/^"""Private/,$d' "$1/build.py"
cat tools/exact_english.py >> "$1/build.py"
sed -n '/^powers=/,/^def norm/{ /^def norm/!p; }' tools/english_math.py >> "$1/build.py"
cat tools/exact_pack.py >> "$1/build.py"
