#!/bin/bash
set -eu
bash tools/package_english_math.sh "$1"
sed -i 's/kalia-english-math-cpu/kalia-worked-math-cpu/g;s/English Math/Worked Math/g;s/kalia-english-math-source/kalia-worked-source-cpu/g' "$1/kernel-metadata.json"
sed -i '/^"""Private/,$d' "$1/build.py"
cat tools/worked_math.py >> "$1/build.py"
sed -n '/^def katex/,/^def verify/{ /^def verify/!p; }' tools/english_math.py | sed "s/z\[0\]\['answer'\]\['Score'\]/len(z[0]['text'])/;s/Solution/Proof/g" >> "$1/build.py"
cat tools/worked_pack.py >> "$1/build.py"
