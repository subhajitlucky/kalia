import base64
import io
import json
from pathlib import Path
import sys
import zipfile
from foundation_eval import CHECKPOINTS


def package(dest,gpu):
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED) as z:
        z.writestr("tools/__init__.py","")
        for path in ("model.py","kv_cache.py","tools/foundation_tasks.py","tools/foundation_eval.py",
                     "tools/train_150m_wide_session.py","docs/results/ktok-v0/ktok_32k.json"):
            z.write(path)
    script="""import base64,io,zipfile,subprocess,tempfile,sys
with tempfile.TemporaryDirectory() as d:
    zipfile.ZipFile(io.BytesIO(base64.b64decode(%r))).extractall(d)
    subprocess.run([sys.executable,'-m','tools.foundation_eval'],cwd=d,check=True)
""" % base64.b64encode(buf.getvalue())
    compile(script,"job","exec")
    sources=[s[0] for s in CHECKPOINTS.values()]+["kalia-wide-academic-v1"]
    meta=dict(id="subhajitlucky/kalia-foundation-screen",title="Kalia Foundation Screen",
              code_file="job.py",language="python",kernel_type="script",is_private=True,
              enable_gpu=gpu,enable_tpu=False,enable_internet=True,dataset_sources=[],
              kernel_sources=["subhajitlucky/"+s for s in sources],competition_sources=[],model_sources=[])
    dest.mkdir()
    (dest/"job.py").write_text(script)
    (dest/"kernel-metadata.json").write_text(json.dumps(meta,indent=2))


if __name__=="__main__":
    package(Path(sys.argv[1]),"--gpu" in sys.argv)
