#!/usr/bin/env bash
# Assemble only the Kaggle submission text. All data work runs on Kaggle.
set -eu
dest="$1"
mkdir -p "$dest"
cat > "$dest/kernel-metadata.json" <<'JSON'
{
 "id":"subhajitlucky/kalia-lean-proof-cpu","title":"Kalia Lean Proof CPU",
 "code_file":"job.py","language":"python","kernel_type":"script",
 "is_private":true,"enable_gpu":false,"enable_tpu":false,"enable_internet":true,
 "dataset_sources":["subhajitlucky/kalia-lean-cpu-inputs"],
 "kernel_sources":[],"competition_sources":[],"model_sources":[]
}
JSON
{
cat <<'PY'
from pathlib import Path
import tempfile,sys,subprocess,os
with tempfile.TemporaryDirectory(dir='/kaggle/working') as folder:
    def put(name,text):
        f=Path(folder)/name
        f.parent.mkdir(exist_ok=True,parents=True)
        f.write_text(text)
    put('tools/__init__.py','')
PY
for path in tools/step5_lean*.py tools/step5_inventory.lean tools/step5_{refs,mm,math,fetch,build,text}.py tools/{foundation_tasks,step4_design,wide_corpus}.py corpus_gates.py tests/test_step5_lean.py docs/results/x64-stage5/manifest.json docs/results/x64-stage5-math/{archive,context}.json; do
    printf "    put('%s',r'''" "$path"
    cat "$path"
    printf "''')\n"
done
cat <<'PY'
    subprocess.run([sys.executable,'-u','-m','tools.step5_lean_job'],cwd=folder,check=True)
PY
} > "$dest/job.py"
