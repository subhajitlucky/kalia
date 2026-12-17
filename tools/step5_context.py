"""Connected proof excerpts with explicit boundary premises for X64's 1024 IDs."""
from collections import Counter
from pathlib import Path
import json
import random
import sys

from tools.step5_math import (ROOT, TRACE, BOOKS, records, references, render,
    signature, alpha, digest, overlap, check, sha, np, tiktoken)

LIMIT = 1024


def view(row, chosen):
    """Original expressions and side conditions. Promote cut edges to premises."""
    topic,line,name,goal,hyps,dv,steps,extra,aux = row
    numbers = sorted(chosen)
    check(numbers and len(set(numbers))==len(numbers) and
          1<=numbers[0]<=numbers[-1]<=len(steps),"invalid proof cut")
    required = set()
    reachable = {numbers[-1]}
    for n in reversed(numbers):
        check(n in reachable, "disconnected subproof")
        for p in steps[n-1][1]:
            if p in chosen:
                reachable.add(p)
            else:
                required.add(p)
    givens = [h for h in hyps if h[1]=="$f" or h[0] in required]
    # Preserve all types and restrictions, including local proof variables.
    givens.extend([None,"$f",expr] for expr in extra)
    for p in sorted(x for x in required if isinstance(x,int)):
        givens.append(["step"+str(p),"$e",steps[p-1][2]])
    remap = {n:i for i,n in enumerate(numbers,1)}
    result = []
    for n in numbers:
        rule,parents,expr = steps[n-1]
        deps = [remap.get(p,"step"+str(p)) if isinstance(p,int) else p for p in parents]
        result.append((rule,deps,expr))
    return [topic,line,name,result[-1][2],givens,dv+aux,result,[],[]]


def excerpts(row,enc):
    """Greedy reverse proof traversal. Never teach an inference twice in a proof."""
    steps = row[6]
    # Tokenize each original formula once for estimating the boundary cost.
    costs = [len(enc.encode_ordinary(" ".join(expr))) for _,_,expr in steps]
    used = set()
    for root in range(len(steps),0,-1):
        if root in used or costs[root-1]>440:
            continue
        selected = {root}
        frontier = {p for p in steps[root-1][1] if isinstance(p,int)}
        # Conservative estimate includes claim, local context and incoming edges.
        size = 2*costs[root-1]+65+sum(costs[p-1]+6 for p in frontier)
        history = []
        while frontier-used:
            p = max(frontier-used)
            new = {q for q in steps[p-1][1] if isinstance(q,int)}-frontier-selected
            cost = 10 + sum(costs[q-1]+6 for q in new)
            if size+cost>=LIMIT and len(selected)>=2:
                break
            size+=cost
            selected.add(p)
            history.append(p)
            frontier.remove(p)
            frontier.update(new)
        while len(selected)>=2:
            candidate = view(row,selected)
            text = render(candidate).replace("Theorem ","Derivation from ",1)
            ids = enc.encode_ordinary(text)
            if len(ids)<LIMIT:
                used.update(selected)
                yield sorted(selected), candidate, text, ids
                break
            selected.remove(history.pop())


def build(folder, dest):
    report = json.loads((folder/"manifest.json").read_text())
    check(report["trace_sha256"]==TRACE and report["books_manifest"]==BOOKS,"unverified parent")
    for name,h in report["files"].items():
        check(sha(folder/name)==h,"changed parent "+name)
    enc = tiktoken.get_encoding("gpt2")
    refs = references()
    dest.mkdir()
    meta = {}
    labels = {}
    for split in ("train","dev"):
        with (folder/(split+".jsonl")).open() as f:
            labels.update({r["label"]:(split,r) for r in map(json.loads,f)})
    # Keep whole derivations first. Deduplicate excerpts against these results.
    claimed = set()
    for row in records():
        if row[2] in labels and labels[row[2]][1]["length"]<LIMIT:
            claimed.add(signature(row)[1])
    rejected = Counter()
    for split in ("train","dev"):
        stats = Counter()
        topics = Counter()
        parents = set()
        index = []
        with (dest/(split+".bin")).open("wb") as out:
            def write(row,selected,ids,text):
                check(0<len(ids)<LIMIT and enc.decode(ids)==text and enc.eot_token not in ids,
                      "invalid encoding")
                idx = dict(label=row[2],source_line=row[1],topic=row[0],steps=selected,
                           offset=out.tell()//2,length=len(ids),sha256=digest(text))
                index.append(idx)
                parents.add(row[2])
                topics[row[0]]+=len(ids)
                stats["tokens"]+=len(ids)
                stats["full" if selected is None else "partial"]+=1
                stats["inferences"]+=len(row[6])
                stats["equality_steps"]+=sum("=" in e for _,_,e in row[6])
                out.write(np.array(ids+[enc.eot_token],dtype="<u2").tobytes())

            for row in records():
                label = row[2]
                if label not in labels or labels[label][0]!=split:
                    continue
                info = labels[label][1]
                if info["length"]<LIMIT:
                    text = render(row)
                    check(digest(text)==info["sha256"],"parent record mismatch")
                    write(row,None,enc.encode_ordinary(text),text)
                    continue
                if split=="dev":
                    continue
                emitted = 0
                for selected,cut,text,ids in excerpts(row,enc):
                    key = signature(cut)[1]
                    if key in claimed:
                        rejected["repeated_statement"]+=1
                        continue
                    if overlap(ids,refs):
                        rejected["exclusion_hit"]+=1
                        continue
                    claimed.add(key)
                    write(cut,selected,ids,text)
                    emitted+=1
                    if emitted>=12:
                        break
        # The index defines a deterministic shuffled traversal, never flatten across proofs.
        random.Random(5202).shuffle(index)
        with (dest/(split+".jsonl")).open("w") as f:
            for r in index:
                f.write(json.dumps(r,separators=(",",":"))+"\n")
        stats["source_proofs"]=len(parents)
        meta[split]=dict(stats,records=len(index),topic_tokens=topics)
        print(split,stats,flush=True)
    (dest/"LICENSE").write_bytes((folder/"LICENSE").read_bytes())
    report = dict(parent=sha(folder/"manifest.json"),context=LIMIT,eos=50256,dtype="<u2",
                  splits=meta,rejected=rejected,files={p.name:sha(p) for p in sorted(dest.iterdir())})
    (dest/"manifest.json").write_text(json.dumps(report,sort_keys=True,indent=2)+"\n")


if __name__=="__main__":
    build(Path(sys.argv[1]),Path(sys.argv[2]))
