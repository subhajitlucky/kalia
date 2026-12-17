"""Package explicit source files and public tokenizer only."""
import base64
import io
import json
from pathlib import Path
import sys
import zipfile


def package(dest,gpu=True):
    files=["model.py","docs/results/ktok-v0/ktok_32k.json"]
    files += ["tools/"+name+".py" for name in (
        "x64_stage3","x64_architecture","x64_decision","foundation_eval",
        "foundation_tasks","train_150m_wide_session")]
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED) as z:
        z.writestr("tools/__init__.py","")
        for path in files:
            z.write(path)
    script="""import base64,io,zipfile,subprocess,tempfile,sys
with tempfile.TemporaryDirectory() as d:
    zipfile.ZipFile(io.BytesIO(base64.b64decode(%r))).extractall(d)
    subprocess.run([sys.executable,'-m','tools.x64_stage3'],cwd=d,check=True)
""" % base64.b64encode(buf.getvalue())
    compile(script,"job","exec")
    title="Kalia X64 Retrofit"+("" if gpu else " CPU")
    meta=dict(id="subhajitlucky/"+title.lower().replace(" ","-"),title=title,
              code_file="job.py",language="python",kernel_type="script",is_private=True,
              enable_gpu=gpu,enable_tpu=False,enable_internet=True,dataset_sources=[],
              kernel_sources=["subhajitlucky/kalia-x64-v150-full5","subhajitlucky/kalia-wide-academic-v1"],
              competition_sources=[],model_sources=[])
    dest.mkdir()
    (dest/"job.py").write_text(script)
    (dest/"kernel-metadata.json").write_text(json.dumps(meta,indent=2))


if __name__=="__main__":
    package(Path(sys.argv[1]),"--cpu" not in sys.argv)
