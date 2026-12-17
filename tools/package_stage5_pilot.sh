#!/bin/bash
set -eu
mkdir -p "$1"
cp docs/results/x64-stage5-mix/pilot-kernel.json "$1/kernel-metadata.json"
{
echo 'import json'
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
cat tools/stage5_pilot.py
} > "$1/pilot.py"
