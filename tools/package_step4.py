"""Private, allowlisted Kaggle experiment. No secrets or checkpoint uploads."""
import base64
import io
import json
from pathlib import Path
import sys
import zipfile
import hashlib
from tools.step4_design import DIGEST, CONFIRM


def package(dest,gpu=True,confirm=False):
    root=Path("out/step4-data")
    assert hashlib.sha256((root/"rows.npz").read_bytes()).hexdigest()==DIGEST
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED) as z:
        z.writestr("tools/__init__.py","")
        for name in ("step4_pilot","step4_design","x64_architecture","x64_stage3","x64_decision","train_150m_wide_session","foundation_eval","foundation_tasks"):
            z.write(f"tools/{name}.py")
        for path in ("model.py","optim.py"):
            z.write(path)
        for name in ("rows.npz","LICENSE","provenance.json"):
            z.write(root/name,name)
        if confirm:
            assert hashlib.sha256((root/"confirm.npz").read_bytes()).hexdigest()==CONFIRM
            for name in ("confirm.npz","confirm-provenance.json"):
                z.write(root/name,name)
    import ast
    with zipfile.ZipFile(io.BytesIO(buf.getvalue())) as z:
        for name in z.namelist():
            if name.endswith(".py"):
                for node in ast.walk(ast.parse(z.read(name))):
                    if isinstance(node,ast.ImportFrom) and (node.module or "").startswith("tools."):
                        assert node.module.replace(".","/")+".py" in z.namelist(),node.module
    script="""import base64,io,zipfile,subprocess,tempfile,sys
with tempfile.TemporaryDirectory() as d:
    zipfile.ZipFile(io.BytesIO(base64.b64decode(%r))).extractall(d)
    subprocess.run([sys.executable,'-m','tools.step4_pilot'],cwd=d,check=True)
""" % base64.b64encode(buf.getvalue())
    if confirm:
        script=script.replace("'tools.step4_pilot']","'tools.step4_pilot','--confirm']")
    compile(script,"job","exec")
    title=("Kalia X64 Retention" if confirm else "Kalia X64 Recipe Pilot")+("" if gpu else " CPU")
    meta=dict(id="subhajitlucky/"+title.lower().replace(" ","-"),title=title,
              code_file="job.py",language="python",kernel_type="script",is_private=True,
              enable_gpu=gpu,enable_tpu=False,enable_internet=True,dataset_sources=[],
              kernel_sources=["subhajitlucky/kalia-x64-v150-full5"],competition_sources=[],model_sources=[])
    dest.mkdir()
    (dest/"job.py").write_text(script)
    (dest/"kernel-metadata.json").write_text(json.dumps(meta,indent=2))


if __name__=="__main__":
    package(Path(sys.argv[1]),"--cpu" not in sys.argv,"--confirm" in sys.argv)
