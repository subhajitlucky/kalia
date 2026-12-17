#!/bin/bash
set -eu
mkdir -p "$1"
cat > "$1/kernel-metadata.json" <<'JSON'
{"id":"subhajitlucky/kalia-english-math-cpu","title":"Kalia English Math CPU","code_file":"build.py","language":"python","kernel_type":"script","is_private":true,"enable_gpu":false,"enable_tpu":false,"enable_internet":true,"dataset_sources":["subhajitlucky/kalia-lean-cpu-inputs"],"kernel_sources":["subhajitlucky/kalia-english-math-source","subhajitlucky/kalia-lean-strict-cpu"],"competition_sources":[],"model_sources":[]}
JSON
{
echo 'import json'
embed_manifest() {
  printf "%s=json.loads(r'''" "$1"
  cat "$2"
  printf "''')\n"
}
embed_manifest BOOKS docs/results/x64-stage5/manifest.json
embed_manifest ARCHIVE docs/results/x64-stage5-math/archive.json
embed_manifest MM docs/results/x64-stage5-math/context.json
embed_manifest LEAN docs/results/x64-stage5-lean/strict/manifest.json
cat tools/english_math.py
} > "$1/build.py"
