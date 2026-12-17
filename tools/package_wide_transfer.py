"""Build the private Kaggle script from an explicit list of public inputs."""
import base64
import io
from pathlib import Path
import sys
import zipfile

FILES = [
    "tools/wide_transfer.py",
    "tools/kalia_sft_data_kernel.py",
    "tools/train_150m_wide_session.py",
    "model.py",
    "docs/results/ktok-v0/ktok_32k.json",
]


def package(dest):
    dest.mkdir(parents=True, exist_ok=False)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("tools/__init__.py", "")
        for name in FILES:
            archive.write(name)
    script = """import base64,io,zipfile,subprocess,tempfile,sys
with tempfile.TemporaryDirectory() as d:
    zipfile.ZipFile(io.BytesIO(base64.b64decode(%r))).extractall(d)
    subprocess.run([sys.executable,'-m','tools.wide_transfer'],cwd=d,check=True)
""" % base64.b64encode(buf.getvalue())
    compile(script, "job", "exec")
    (dest / "job.py").write_text(script)
    (dest / "kernel-metadata.json").write_bytes(
        Path("kaggle/kernel-metadata-wide-transfer.json").read_bytes())


if __name__ == "__main__":
    package(Path(sys.argv[1]))
