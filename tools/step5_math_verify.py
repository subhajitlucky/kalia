"""Check the serialized outputs against every retained step in the pinned replay."""
from collections import defaultdict
import json
from pathlib import Path
import sys
from tools.step5_math import (check, sha, records, digest, tiktoken, np, references,
                              overlap, TRACE, SOURCE)


def inspect_text(row, chosen, text):
    """Independent of render() and view(). Reconstruct all lines from source IDs."""
    topic,line,label,goal,hyps,dv,steps,extra,aux = row
    whole = chosen is None
    nums = list(range(1,len(steps)+1)) if whole else chosen
    check(len(nums)>=2 and nums==sorted(set(nums)) and 1<=nums[0]<=nums[-1]<=len(steps),"range")
    mapping = {n:str(j) for j,n in enumerate(nums,1)}
    expected = [("Theorem " if whole else "Derivation from ")+label]
    types = [e for _,k,e in hyps if k=="$f"] + ([] if whole else extra)
    for k in ["setvar","class","wff"]:
        names = [v for t,v in types if t==k]
        if names:
            expected.append(" ".join([k]+names))
    def conditions(title,pairs):
        if pairs:
            expected.append(title+" "+", ".join(a+" "+b for a,b in pairs))
    conditions("Distinct",dv if whole else dv+aux)
    deps = {p for n in nums for p in steps[n-1][1]}
    given = set()
    for h,k,e in hyps:
        if k=="$e" and (whole or h in deps):
            given.add(h)
            expected.append(f"Given {h}  "+" ".join(e))
    for n in sorted(p for p in deps if isinstance(p,int) and p not in mapping):
        check(0<n<nums[-1],"invalid incoming edge")
        expected.append(f"Given step{n}  "+" ".join(steps[n-1][2]))
    check(not whole or steps[-1][2]==goal,"goal mismatch")
    expected.append("Claim "+" ".join(steps[nums[-1]-1][2]))
    if whole:
        conditions("Local",extra)
        conditions("Local distinct",aux)
    expected.append("Proof")
    for n in nums:
        name,parents,expr=steps[n-1]
        refs=[]
        for p in parents:
            if type(p) is int:
                check(0<p<n, "noncausal edge")
                refs.append(mapping.get(p,f"step{p}"))
            else:
                check(p in given,"unknown premise")
                refs.append(p)
        reason = name+(" ("+", ".join(refs)+")" if refs else "")
        expected.append(mapping[n]+". "+reason+"  "+" ".join(expr))
    check(text.split("\n")==expected,"rendered proof changed "+label)
    return len(nums)


def audit(folder,short):
    manifest = json.loads((folder/"manifest.json").read_text())
    if not short:
        check(manifest["source_sha256"]==SOURCE and manifest["trace_sha256"]==TRACE,"unverified parent")
    for name,h in manifest["files"].items():
        check(sha(folder/name)==h,"changed file "+name)
    enc = tiktoken.get_encoding("gpt2")
    grouped = defaultdict(list)
    data = {}
    refs = references()
    for split in ("train","dev"):
        data[split]=np.memmap(folder/(split+".bin"),mode="r",dtype="<u2")
        with (folder/(split+".jsonl")).open() as f:
            rows = sorted(map(json.loads,f),key=lambda x:x["offset"])
        cursor=0
        for item in rows:
            check(item["offset"]==cursor,"broken offsets")
            cursor+=item["length"]+1
            check(not short or item["length"]<1024,"exceeds context")
            check(data[split][cursor-1]==50256,"missing boundary")
            grouped[item["label"]].append((split,item))
        check(cursor==len(data[split]),"file size")
        for pos in range(0,cursor,32768):
            check(not overlap(data[split][pos:pos+32780],refs),"exclusion match")
    src = None if short else (folder/"derivations.jsonl").open("rb")
    total = 0
    count = 0
    for row in records():
        used = set()
        for split,item in grouped.pop(row[2],[]):
            check((split=="dev")== (row[0]=="graph-theory") and row[0]==item["topic"],"topic leak")
            check(row[1]==item.get("source_line",item.get("line")),"wrong pointer")
            start = item["offset"]
            ids = data[split][start:start+item["length"]].tolist()
            text = enc.decode(ids,errors="strict")
            check(digest(text)==item["sha256"] and 50256 not in ids,"corrupt text")
            chosen = item["steps"] if short else None
            if not short:
                src.seek(item["byte"])
                check(json.loads(src.readline())==dict(label=row[2],text=text),"bad archive pointer")
            numbers = chosen if chosen is not None else range(1,len(row[6])+1)
            check(not used.intersection(numbers),"repeated source step")
            used.update(numbers)
            total+=inspect_text(row,chosen,text)
            count+=1
    if src:
        src.close()
    check(not grouped,"unknown theorem")
    check(sum(v["inferences" if short else "steps"] for v in manifest["splits"].values())==total,
          "inference count mismatch")
    print(folder,count,"records",total,"checked proof steps",flush=True)


if __name__=="__main__":
    parent,child = map(Path,sys.argv[1:])
    check(json.loads((child/"manifest.json").read_text())["parent"]==sha(parent/"manifest.json"),"parent mismatch")
    audit(parent,False)
    audit(child,True)
