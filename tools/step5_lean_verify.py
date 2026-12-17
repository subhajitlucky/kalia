"""Recheck packaged records against the archive and exported kernel names."""
from collections import Counter
import json
from pathlib import Path
import sys
from tools.step5_lean_check import BASE, DOC, audit, inventory
from tools.step5_lean_data import candidates
from tools.step5_math import check, digest, sha, tiktoken, np, references, overlap
from tools.step5_lean_pack import prior_hits


def check_release(folder):
    meta=json.loads((folder/"manifest.json").read_text())
    check(meta["certificate"]==audit(),"kernel certificate changed")
    for name,h in meta["files"].items():
        check(sha(folder/name)==h,"file changed "+name)
    enc=tiktoken.get_encoding("gpt2")
    rows={}
    files=set()
    hashes=set()
    refs=references()
    windows=[]
    for split in ("dev","train"):
        data=np.memmap(folder/(split+".bin"),dtype="<u2",mode="r")
        pos=0
        count=0
        modules=set()
        with (folder/(split+".jsonl")).open() as f:
            for r in map(json.loads,f):
                name=r["name"]
                n=r.pop("length")
                check(r.pop("offset")==pos and 90<=n<=1023 and data[pos+n]==50256,"boundary")
                text=r["text"]
                ids=data[pos:pos+n]
                check(enc.decode(ids,errors="strict")==text and enc.encode_ordinary(text)==ids.tolist(),
                      "encoding error")
                check(r["split"]==split and name not in rows and digest(text)==r["sha256"] and
                      r["sha256"] not in hashes,"duplicate or mismatch")
                hashes.add(r["sha256"])
                check(not overlap(ids,refs),"prior data match")
                windows.append(ids)
                modules.add(r["file"])
                rows[name]=r
                pos+=n+1
                count+=1
        check(not modules.intersection(files),"shared module")
        files.update(modules)
        check(pos==len(data) and count==meta["stats"][split]["records"] and
              pos-count==meta["stats"][split]["tokens"],"summary mismatch")
    del refs
    names=set(json.loads((BASE/"names.json").read_text()))
    for split,record in candidates(inventory(),names,enc,Counter()):
        if record["name"] in rows:
            check(dict(split=split,**record)==rows.pop(record["name"]),"source changed")
    check(not rows,"unmatched theorem")
    check(len(prior_hits(windows))==0,"Metamath overlap")
    print("Source and token checks passed",len(hashes),"theorems",len(files),"files")


def gate(folder):
    manifest=DOC/"manifest.json"
    check(sha(folder/"manifest.json")==sha(manifest),"unreviewed build")
    for name,h in json.loads(manifest.read_text())["files"].items():
        check(sha(folder/name)==h,"changed artifact "+name)


if __name__=="__main__":
    folder=Path(sys.argv[1])
    if "--gate" in sys.argv:
        gate(folder)
        print("Verified local Lean shard hashes")
    else:
        check_release(folder)
