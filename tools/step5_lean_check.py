"""Pinned Lean 3 Mathlib, CPU kernel check plus exported axiom audit."""
from functools import lru_cache
from pathlib import Path
import hashlib
import json
import os
import re
import subprocess
import tarfile
from tools.step5_refs import ROOT, sha
from tools.step5_fetch import fetch
from tools.step5_mm import check

BASE = ROOT/"lean-src"
SRC = BASE/"lib/src"
DOC = Path("docs/results/x64-stage5-lean")
REV = "a24b49651609f10c8f7da60bf328c540d85d9252"
LEAN = "lean-3.33.0-linux"
INPUTS = {
    "mathlib.tgz": ("https://codeload.github.com/leanprover-community/mathlib/tar.gz/"+REV,
        "86aab3394528a9404529b1a3c24080241d29bcb11654fd090b1fdd57aa10ec3b"),
    "edge.xz": ("https://oleanstorage.azureedge.net/mathlib/"+REV+".tar.xz",
        "e9ef7f4f43ea7558f208095a41701664051379bb91af23f38c9573fe2fe5f034"),
    "lean.tgz": ("https://github.com/leanprover-community/lean/releases/download/v3.33.0/"+LEAN+".tar.gz",
        "81191529b68dc71e96c9f9a196d3ec75fe3e028c4fe35eb987fd85ebbe524a58"),
}
SKIP = {"deprecated","meta","tactic","testing","system","control"}


def prepare():
    for filename,(url,h) in INPUTS.items():
        fetch(BASE/filename,url,h)
        with tarfile.open(BASE/filename) as t:
            for m in t:
                if not m.isfile():
                    continue
                if filename=="lean.tgz":
                    dest=BASE/m.name
                    root=BASE/LEAN
                elif filename=="mathlib.tgz":
                    rel=m.name.split("/",1)[1]
                    if not rel.endswith(".lean") and rel not in ("LICENSE","leanpkg.toml","README.md"):
                        continue
                    root=BASE/"lib"
                    dest=root/rel
                else:
                    if not m.name.endswith(".olean"):
                        continue
                    root=SRC
                    dest=BASE/"lib"/m.name
                check(dest.resolve().is_relative_to(root.resolve()),"archive path")
                dest.parent.mkdir(exist_ok=True,parents=True)
                dest.write_bytes(t.extractfile(m).read())
                if dest.parent==BASE/LEAN/"bin":
                    dest.chmod(0o755)
    (BASE/"all.lean").write_text(driver())


def driver():
    modules = [p.relative_to(SRC).with_suffix("").as_posix().replace("/",".")
               for p in sorted(SRC.rglob("*.lean")) if p.with_suffix(".olean").is_file()
               and p.relative_to(SRC).parts[0] not in SKIP]
    check(len(modules)==1589,"unexpected import list")
    return "".join("import "+m+"\n" for m in modules)+Path("tools/step5_inventory.lean").read_text()


def verify():
    env = dict(os.environ,LEAN_PATH=str((BASE/LEAN/"lib/lean/library").resolve())+":"+str(SRC.resolve()))
    for cmd,log in [(["lean","-j2","--export=math.export","all.lean"],"export.log"),
                    (["lean","-t0","-j2","all.lean"],"all.log")]:
        with (BASE/log).open("w") as out:
            subprocess.run([LEAN+"/bin/"+cmd[0],*cmd[1:]],cwd=BASE,env=env,
                           stdout=out,stderr=subprocess.STDOUT,check=True)


def inventory():
    result={}
    with (BASE/"all.log").open() as f:
        trusted=False
        for line in f:
            if line.strip()=="TRUST|0":
                trusted=True
            check("error:" not in line and "uses sorry" not in line,"Lean error")
            if "/lib/src/" in line and ".lean|" in line:
                file,n,col,name=line.rstrip().rsplit("/lib/src/",1)[1].split("|",3)
                result.setdefault((file,int(n),int(col)),set()).add(name)
    check(trusted and len(result)>10000,"missing kernel inventory")
    return result


def audit():
    for name,(_,h) in INPUTS.items():
        check(sha(BASE/name)==h,"input changed")
    check((BASE/"all.lean").read_text()==driver(),"driver changed")
    results=inventory()
    info=exported().copy()
    info.update(revision=REV,inputs=INPUTS,imports=1589,trust=0,positions=len(results),driver_sha256=sha(BASE/"all.lean"))
    (BASE/"certificate.json").write_text(json.dumps(info,indent=2)+"\n")
    return json.loads(json.dumps(info))


ALLOWED = {"classical.choice","propext","quot.sound"}


def parse_export(path):
    # Propagate excluded assumptions through both types and values. Revisit
    # shared expressions if a name was already referenced before being blocked.
    names={0:""}
    blocked=set()
    axioms=set()
    definitions=set()
    while True:
        flags=bytearray()
        referenced=set()
        old=blocked.copy()
        with path.open("rb") as f:
            for line in f:
                if line.startswith(b"#"):
                    fields=line.split()
                    kind=fields[0]
                    if kind==b"#IND":
                        n=int(fields[2])
                        end=5+2*int(fields[4])
                        if flags[int(fields[3])] or any(flags[int(i)] for i in fields[6:end:2]):
                            blocked.update((names[n],names[n]+".rec"))
                            blocked.update(names[int(i)] for i in fields[5:end:2])
                    elif kind in (b"#DEF",b"#AX"):
                        name=names[int(fields[1])]
                        if kind==b"#AX":
                            axioms.add(name)
                            if name not in ALLOWED or flags[int(fields[2])]:
                                blocked.add(name)
                        else:
                            definitions.add(name)
                            if flags[int(fields[2])] or flags[int(fields[3])]:
                                blocked.add(name)
                    continue
                if b" #E" in line:
                    parts=line.split()
                    kind=parts[1]
                    if int(parts[0])!=len(flags):
                        raise ValueError("expression order "+str(parts[:2]))
                    if kind==b"#EC":
                        name=names[int(parts[2])]
                        bad=name in blocked
                        if not bad:
                            referenced.add(name)
                    elif kind in (b"#EA",b"#EP",b"#EL"):
                        bad=flags[int(parts[-1])] or flags[int(parts[-2])]
                    elif kind==b"#EZ":
                        bad=any(flags[int(i)] for i in parts[-3:])
                    elif kind in (b"#ES",b"#EV"):
                        bad=False
                    else:
                        raise ValueError("unknown expression "+str(kind))
                    flags.append(bad)
                elif b" #NS " in line or b" #NI " in line:
                    i,_,parent,name=line.decode().rstrip("\n").split(" ",3)
                    prefix=names[int(parent)]
                    names[int(i)]=(prefix+"." if prefix else "")+name
        if not (blocked-old).intersection(referenced):
            break
    return definitions-blocked, dict(exported_definitions=len(definitions),axioms=sorted(axioms),
        excluded_axioms=sorted(axioms-ALLOWED),excluded_definitions=len(definitions & blocked))


@lru_cache(maxsize=1)
def exported():
    path=BASE/"math.export"
    definitions,info=parse_export(path)
    check(ALLOWED.issubset(info["axioms"]) and len(definitions)>10000,"incomplete export")
    info["export_sha256"]=sha(path)
    (BASE/"names.json").write_text(json.dumps(sorted(definitions)))
    return info


if __name__=="__main__":
    prepare()
    verify()
    print(audit())
