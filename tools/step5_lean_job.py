"""Kaggle CPU only. Run inside an isolated temporary working directory."""
import os
import sys
import shutil
import time
import json
import subprocess
from pathlib import Path

if not Path("/kaggle/input").is_dir() or any(Path("/dev").glob("nvidia[0-9]*")):
    raise RuntimeError("Kaggle CPU required")
os.environ["CUDA_VISIBLE_DEVICES"]=""
from tools.step5_lean_check import BASE, SRC, LEAN, INPUTS, prepare, check, sha, ROOT
from tools.step5_lean_pack import build
from tools.step5_lean_verify import check_release

OUT = Path("/kaggle/working")
START = time.monotonic()


def report(msg):
    print(round(time.monotonic()-START),msg,flush=True)


def mount():
    main,=Path("/kaggle/input").rglob("mathlib.tgz.bin")
    data=main.parent
    BASE.mkdir(exist_ok=True,parents=True)
    for name in INPUTS:
        (BASE/name).symlink_to(data/(name+".bin"))
    (ROOT/"references.bin").symlink_to(data/"references.bin")
    for key,file in [("books-01","x64-stage5/manifest.json"),("math-01","x64-stage5-math/archive.json"),
                     ("math-1024","x64-stage5-math/context.json")]:
        folder=ROOT/key
        folder.mkdir()
        manifest=Path("docs/results")/file
        shutil.copyfile(manifest,folder/"manifest.json")
        for split in ("train","dev"):
            (folder/(split+".bin")).symlink_to(data/(key+"-"+split+".bin"))
    prepare()


def kernel():
    from tools.step5_lean_check import exported
    env=dict(os.environ,LEAN_PATH=str((BASE/LEAN/"lib/lean/library").resolve())+":"+str(SRC.resolve()))
    for name,args in [("export.log",["-j2","--export=math.export"]),("all.log",["-t0","-j2"])]:
        report("starting "+name)
        with (BASE/name).open("w") as log:
            proc=subprocess.Popen([LEAN+"/bin/lean",*args,"all.lean"],cwd=BASE,env=env,
                                  stdout=log,stderr=subprocess.STDOUT)
            while True:
                try:
                    rc=proc.wait(timeout=180)
                    break
                except subprocess.TimeoutExpired:
                    stats=Path("/proc/"+str(proc.pid)+"/status")
                    if stats.exists():
                        report(name+" "+str([s for s in stats.read_text().splitlines()
                                            if s.startswith(("VmRSS:","VmHWM:"))]))
        if rc!=0:
            print((BASE/name).read_text(errors="replace")[-1200:],flush=True)
            raise RuntimeError(name+" exit "+str(rc))
        shutil.copyfile(BASE/name,OUT/(name+".txt"))
        if name=="export.log":
            info=exported()
            report("export "+str(info))
            (OUT/"export.json").write_text(json.dumps(info,indent=2))
        report("completed "+name)


def main():
    report("private CPU job started")
    mount()
    report("pinned archives ready")
    subprocess.run([sys.executable,"-m","pytest","-q","tests/test_step5_lean.py"],check=True)
    import tiktoken
    tiktoken.get_encoding("gpt2")
    report("tests and GPT-2 ready")
    kernel()
    report("trust-zero check complete")
    from tools.step5_lean_check import audit
    audit()
    for file in ("certificate.json","names.json"):
        shutil.copyfile(BASE/file,OUT/file)
    dest=Path("lean-01")
    build(dest)
    check_release(dest)
    import random
    sample=random.Random(5302).sample((dest/"train.jsonl").read_text().splitlines(),40)
    (OUT/"preview.txt").write_text("\n\n".join(r["name"]+"\n"+r["text"] for r in map(json.loads,sample)))
    shutil.copytree(dest,OUT/"lean-01")
    report("output validated and saved")


if __name__=="__main__":
    main()
