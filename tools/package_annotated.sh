#!/bin/bash
set -eu
bash tools/package_english_math.sh "$1"
cp docs/results/x64-stage5-english/kernel-metadata.json "$1/kernel-metadata.json"
sed -i '/^"""Private/,$d' "$1/build.py"
sed '/^enc=tiktoken/,$d' tools/annotated_math.py >> "$1/build.py"
sed -n '/^powers=/,/^def norm/{ /^def norm/!p; }' tools/english_math.py | sed "s/,('math-01',ARCHIVE),('math-1024',MM)//" >> "$1/build.py"
sed -n '/^enc=tiktoken/,$p' tools/annotated_math.py >> "$1/build.py"
