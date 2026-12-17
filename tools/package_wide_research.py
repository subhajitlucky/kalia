"""Bundle only required files for each private kernel."""
from pathlib import Path
import base64
import io
import json
import sys
import zipfile

PARENT = "subhajitlucky/kalia-150m-wide-wiki103"
CORPUS = "subhajitlucky/kalia-wide-academic-v1"


def package(arm, dest):
    gpu = arm != "corpus"
    assert arm in ("corpus","loop","memory","merge")
    module = "wide_pair" if gpu else "wide_academic"
    files = ["tools/wide_academic.py","tools/wide_corpus.py","docs/results/ktok-v0/ktok_32k.json"]
    files += ["model.py","tools/train_150m_wide_session.py"]
    if gpu:
        files += ["tools/wide_pair.py"]
    if arm=="merge":
        module="wide_merge"
        files+=["tools/wide_merge.py","tools/wide_transfer.py","tools/kalia_sft_data_kernel.py"]
    buf = io.BytesIO()
    with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED) as z:
        z.writestr("tools/__init__.py","")
        if arm in ("loop","memory"):
            z.write("docs/results/wide-research/active.json","active.json")
        for name in files:
            z.write(name)
    script = """import base64,io,zipfile,subprocess,tempfile,sys
with tempfile.TemporaryDirectory() as d:
    zipfile.ZipFile(io.BytesIO(base64.b64decode(%r))).extractall(d)
    subprocess.run([sys.executable,'-m','tools.%s','%s'],cwd=d,check=True)
""" % (base64.b64encode(buf.getvalue()),module,arm)
    compile(script,"job","exec")
    slug = "subhajitlucky/kalia-wide-"+arm+"-pair" if gpu else CORPUS
    meta = dict(id=slug,title=slug.split("/")[1].replace("-"," ").title(),
                code_file="job.py",language="python",kernel_type="script",
                is_private=True,enable_gpu=gpu,enable_tpu=False,enable_internet=True,
                dataset_sources=[] if gpu else ["Cornell-University/arxiv"],competition_sources=[],model_sources=[],
                kernel_sources=[PARENT,CORPUS] if gpu else [])
    if arm=="merge":
        meta["kernel_sources"].append("subhajitlucky/kalia-wide-transfer")
    if arm in ("loop","memory"):
        meta["kernel_sources"][0]=json.loads(Path("docs/results/wide-research/active.json").read_text())["source"]
    dest.mkdir(exist_ok=False)
    (dest/"job.py").write_text(script)
    (dest/"kernel-metadata.json").write_text(json.dumps(meta,indent=2))


if __name__=="__main__":
    package(sys.argv[1],Path(sys.argv[2]))
