"""Create a credential-free, private Kaggle CPU script."""
import base64
import io
import json
from pathlib import Path
import sys
import zipfile
from x64_consolidate import SOURCES
from kalia_n4_equation_retrain import prompt


def package(dest):
    root=Path("docs/results")
    chat=json.loads((root/"2026-12-07-evaluations/x65_chat_results.json").read_text())
    signs=json.loads((root/"n4-shortcut-test/questions.json").read_text())[:80]
    qa=[[r["prompt"],r["gold"].split("|")[0]] for r in chat["details"]["base"]["qa"]]
    assert len(qa)==20 and [r["group"] for r in signs]==[i//4 for i in range(80)]
    tasks=dict(qa=qa,signs=[[prompt(r),r["plus"]] for r in signs])
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,"w",zipfile.ZIP_DEFLATED) as z:
        z.writestr("tools/__init__.py","")
        z.writestr("tasks.json",json.dumps(tasks))
        for path in ("model.py","tools/x64_consolidate.py","tools/train_150m_wide_session.py"):
            z.write(path)
    script="""import base64,io,zipfile,subprocess,tempfile,sys
with tempfile.TemporaryDirectory() as d:
    zipfile.ZipFile(io.BytesIO(base64.b64decode(%r))).extractall(d)
    subprocess.run([sys.executable,'-m','tools.x64_consolidate'],cwd=d,check=True)
""" % base64.b64encode(buf.getvalue())
    compile(script,"job","exec")
    meta=dict(id="subhajitlucky/kalia-x64-consolidate",title="Kalia X64 Consolidate",
              code_file="job.py",language="python",kernel_type="script",is_private=True,
              enable_gpu=False,enable_tpu=False,enable_internet=True,dataset_sources=[],
              kernel_sources=["subhajitlucky/"+s[0] for s in SOURCES.values()],
              competition_sources=[],model_sources=[])
    dest.mkdir()
    (dest/"job.py").write_text(script)
    (dest/"kernel-metadata.json").write_text(json.dumps(meta,indent=2))


if __name__=="__main__":
    package(Path(sys.argv[1]))
