"""Deduplicate, exclude prior material and pack compiler-linked Mathlib snippets."""
import json
from pathlib import Path
from collections import Counter, defaultdict
import random
import re
import sys
import hashlib
from tools.step5_lean_check import BASE, REV, audit
from tools.step5_lean_data import run
from tools.step5_math import check, sha, digest, references, overlap, np, tiktoken, window_hashes
from tools.step5_refs import ROOT


def verify_inputs():
    for folder,meta in [("math-01","archive"),("math-1024","context")]:
        record = json.loads((Path("docs/results/x64-stage5-math")/(meta+".json")).read_text())
        for name in ("train.bin","dev.bin"):
            check(sha(ROOT/folder/name)==record["files"][name],"changed prior math")


def prior_hits(arrays):
    # Candidate hashes are much smaller than the combined previous streams.
    hashes=np.unique(np.concatenate([window_hashes(a) for a in arrays]))
    hits=set()
    for parent in ["math-01","math-1024"]:
        for split in ["train","dev"]:
            arr=np.memmap(ROOT/parent/(split+".bin"),dtype="<u2",mode="r")
            for i in range(0,len(arr),65536):
                words=window_hashes(arr[i:i+65536+12])
                idx=np.searchsorted(hashes,words)
                hits.update(words[hashes[idx.clip(max=len(hashes)-1)]==words])
    return np.array(sorted(hits),dtype=np.uint64)


def normalized(text):
    text=re.sub(r"^(?:theorem|lemma)\s+\S+","",text)
    return re.findall(r"\w+|[^\s\w]",text)


def deduplicate(rows,stats):
    # Keep the holdout first. Reject repeated statements and high-overlap proof text.
    seen=set()
    grams=set()
    for row in sorted(rows,key=lambda x:x["split"]):
        tokens=normalized(row["text"])
        head=" ".join(normalized(row["text"].split(":=",1)[0]))
        features={hashlib.blake2b(" ".join(tokens[i:i+9]).encode(),digest_size=8).digest()
                  for i in range(len(tokens)-8)}
        if head in seen or len(features & grams)>=.65*len(features):
            stats["near_copy"]+=1
            continue
        seen.add(head)
        grams.update(features)
        yield row


def build(dest):
    verify_inputs()
    cert=audit()
    run()
    enc=tiktoken.get_encoding("gpt2")
    refs=references()
    rejects=Counter(json.loads((BASE/"rejections.json").read_text()))
    rows=[]
    with (BASE/"candidates.jsonl").open() as f:
        for row in map(json.loads,f):
            ids=np.array(enc.encode_ordinary(row["text"]),dtype="<u2")
            if overlap(ids,refs):
                rejects["prior_exclusion"]+=1
                continue
            row["_ids"]=ids
            rows.append(row)
    del refs
    print("candidates",len(rows),flush=True)
    previous=prior_hits([r["_ids"] for r in rows])
    clean=[]
    for row in rows:
        if len(previous) and overlap(row["_ids"],previous):
            rejects["metamath_overlap"]+=1
            continue
        clean.append(row)
    output=defaultdict(list)
    for row in deduplicate(clean,rejects):
        output[row["split"]].append(row)
    dest.mkdir()
    stats={}
    for split in ("train","dev"):
        items=output[split]
        check(len(items)>0,"empty "+split)
        random.Random(5301).shuffle(items)
        topics=Counter()
        with (dest/(split+".bin")).open("wb") as binary, (dest/(split+".jsonl")).open("w") as out:
            for row in items:
                ids=row.pop("_ids")
                row.update(offset=binary.tell()//2,length=len(ids))
                topics[row["topic"]]+=len(ids)
                binary.write(ids.tobytes())
                binary.write(np.array([50256],dtype="<u2").tobytes())
                out.write(json.dumps(row,ensure_ascii=False)+"\n")
        stats[split]=dict(records=len(items),tokens=sum(topics.values()),topics=topics,
                          modules=len({r["file"] for r in items}),
                          calc=sum(bool(re.search(r"\bcalc\b",r["text"])) for r in items))
    (dest/"LICENSE").write_bytes((BASE/"lib/LICENSE").read_bytes())
    (dest/"NOTICE.txt").write_text(
        "Lean 3 mathlib, https://github.com/leanprover-community/mathlib3/tree/"+REV+
        "\nApache License 2.0. Per-file author and copyright headers in the JSONL indexes.\n"
        "Changes: selected excerpts, removed comments and leading attributes, normalized whitespace.\n"
        "Use within the source module environment. Excerpts may require section variables and imports.\n")
    report=dict(certificate=cert,stats=stats,rejected=rejects,tokenizer="gpt2",eos=50256,dtype="<u2",
                files={p.name:sha(p) for p in sorted(dest.iterdir())})
    (dest/"manifest.json").write_text(json.dumps(report,indent=2,sort_keys=True)+"\n")
    print(stats)


if __name__=="__main__":
    build(Path(sys.argv[1]))
