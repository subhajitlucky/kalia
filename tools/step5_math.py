"""Build an X64 formal-math candidate. CPU only, no model dependencies."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import subprocess
import tarfile
import numpy as np
import tiktoken

from tools.step5_mm import parse, check
from tools.step5_refs import ROOT, sha, window_hashes
from tools.step5_build import overlap

SRC = ROOT/"math-src"
DOC = Path("docs/results/x64-stage5-math")
REV = "27abc3a4bf1fb61d403cba8203397d6b64a5801a"
ARCHIVE = "e10d8fc85e1d90e9451c7d9f7775f01e5cd6d255904235736016520f298a7504"
SOURCE = "b61f8212a8f1e14a245e433b615c92d7a75f297d24fb0477e6f023f5158376f8"
CHECKER = "7426fe8483bf5265b02f37df92080e9a117a84691cb376433327e28fb443bdc6"
TRACE = "7ad6fc3cc4df43ab16940e8883714674b34218df90371fb54fe686b5546f5efc"
BOOKS = "75367e7e0e581622772525de8f166ba099ced1de5a92868145d9ab0b9b3ca3d0"


def certificates():
    check(sha(SRC/"corpus.tar.gz")==ARCHIVE,"archive mismatch")
    with tarfile.open(SRC/"corpus.tar.gz") as archive:
        for name in ["set.mm","LICENSE"]:
            data = archive.extractfile(f"set.mm-{REV}/{name}").read()
            (SRC/name).write_bytes(data)
    check(sha(SRC/"set.mm")==SOURCE,"wrong database")
    checker = SRC/"verifier/usr/bin/metamath"
    check(sha(checker)==CHECKER,"wrong verifier")
    log = subprocess.run([checker.resolve()],cwd=SRC,check=True,capture_output=True,
        text=True,input="set scroll continuous\nread set.mm\nverify proof *\nexit\n",timeout=180)
    check("40413 are $p" in log.stdout and "All proofs in the database were verified" in log.stdout
          and not log.stderr and "?Error" not in log.stdout,"Metamath verification failed")
    (SRC/"verify.log").write_text(log.stdout)
    with (SRC/"set.mm").open() as stream,(SRC/"proofs.jsonl").open("w") as out:
        for topic,line,r,steps,extra,aux in parse(stream):
            item = [topic,line,r.name,r.expr,[(h.name,h.kind,h.expr) for h in r.hyps],
                    r.distinct,steps,extra,aux]
            out.write(json.dumps(item,separators=(",",":"))+"\n")
    check(sha(SRC/"proofs.jsonl")==TRACE,"proof replay changed")


def references():
    folder = ROOT/"books-01"
    check(sha(folder/"manifest.json")==BOOKS,"unknown textbook reference")
    report = json.loads((folder/"manifest.json").read_text())
    check(sha(ROOT/"references.bin")==report["excluded"]["sha256"],"wrong exclusion index")
    arrays = [np.fromfile(ROOT/"references.bin",dtype="<u8")]
    for name in ["train.bin","dev.bin"]:
        check(sha(folder/name)==report["files"][name],"changed textbook")
        ids = np.fromfile(folder/name,dtype="<u2")
        arrays.extend(window_hashes(ids[i:i+32780]) for i in range(0,len(ids),32768))
    return np.sort(np.concatenate(arrays))


def alpha(expr, types, ids=None):
    # Independent numbering per variable type is unnecessary as types are encoded.
    if ids is None:
        ids = {}
    return tuple((types[x],ids.setdefault(x,len(ids))) if x in types else x for x in expr)


def signature(row):
    topic,line,name,goal,hyps,dv,steps,extra,aux = row
    types = {expr[1]:expr[0] for _,k,expr in hyps if k=="$f"}
    types.update({v:k for k,v in extra})
    ids = {}
    statement = tuple(alpha(e,types,ids) for e in [goal]+[h for _,k,h in hyps if k=="$e"])
    return types,statement


def render(row):
    topic,line,name,goal,hyps,dv,steps,extra,aux = row
    check(steps and steps[-1][2]==goal and goal[0]=="|-","incomplete proof "+name)
    lines = ["Theorem "+name]
    for kind in ("setvar","class","wff"):
        names = [x[1] for _,k,x in hyps if k=="$f" and x[0]==kind]
        if names:
            lines.append(kind+" "+" ".join(names))
    check(all(e[0] in ("setvar","class","wff") for _,k,e in hyps if k=="$f"),"unknown type")
    def pairs(p):
        return ", ".join(" ".join(x) for x in p)
    if dv:
        lines.append("Distinct "+pairs(dv))
    prior = set()
    for label,k,e in hyps:
        if k=="$e":
            prior.add(label)
            lines.append("Given "+label+"  "+" ".join(e))
    lines.append("Claim "+" ".join(goal))
    if extra:
        lines.append("Local "+pairs(extra))
    if aux:
        lines.append("Local distinct "+pairs(aux))
    lines.append("Proof")
    for i,(label,parents,expr) in enumerate(steps,1):
        check(all(p in prior for p in parents) and expr[0]=="|-","unbound step")
        refs = " ("+", ".join(map(str,parents))+")" if parents else ""
        lines.append(f"{i}. {label}{refs}  "+" ".join(expr))
        prior.add(i)
    return "\n".join(lines)


def records():
    check(sha(SRC/"proofs.jsonl")==TRACE,"unverified trace")
    with (SRC/"proofs.jsonl").open() as f:
        for line in f:
            yield json.loads(line)


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def select(dest,refs,enc):
    blocked = {signature(row)[1][0] for row in records() if row[0]=="graph-theory"}
    leaked = set()
    seen = set()
    skeletons = set()
    rejects = Counter()
    indexes = {"train":[], "dev":[]}
    with (dest/"derivations.jsonl").open("wb") as out:
        for row in records():
            topic,line,label,goal,hyps,dv,steps,extra,aux = row
            split = "dev" if topic=="graph-theory" else "train"
            if len(steps)<2:
                rejects["short"]+=1
                continue
            types,statement = signature(row)
            if split=="dev" and statement[0] in leaked:
                rejects["held_goal_in_train"]+=1
                continue
            if statement in seen:
                rejects["same_normalized_statement"]+=1
                continue
            # Near copies with the same result and identical inference sequence.
            outline = (statement[0],tuple(s[0] for s in steps))
            if outline in skeletons:
                rejects["same_goal_and_rule_trace"]+=1
                continue
            text = render(row)
            ids = enc.encode_ordinary(text)
            if overlap(ids,refs):
                rejects["reference_overlap"]+=1
                continue
            check(enc.decode(ids)==text and enc.eot_token not in ids,"token round trip")
            if split=="train":
                for expr in [goal]+[e for _,k,e in hyps if k=="$e"]+[e for _,_,e in steps]:
                    a = alpha(expr,types)
                    if a in blocked:
                        leaked.add(a)
            seen.add(statement)
            skeletons.add(outline)
            indexes[split].append(dict(label=label,topic=topic,line=line,byte=out.tell(),
                 length=len(ids),steps=len(steps),equalities=sum("=" in e for _,_,e in steps),
                 sha256=digest(text)))
            out.write((json.dumps(dict(label=label,text=text),separators=(",",":"))+"\n").encode())
    return indexes,rejects


def pack(dest,split,rows,enc,refs):
    random.Random(5201).shuffle(rows)
    stats = Counter()
    topics = Counter()
    with (dest/"derivations.jsonl").open("rb") as src,(dest/(split+".bin")).open("wb") as out:
        for row in rows:
            src.seek(row["byte"])
            text = json.loads(src.readline())["text"]
            ids = enc.encode_ordinary(text)
            row["offset"] = out.tell()//2
            out.write(np.asarray(ids+[enc.eot_token],dtype="<u2").tobytes())
            topics[row["topic"]]+=1
            stats.update(dict(proofs=1,tokens=len(ids),steps=row["steps"],
                              equality_steps=row["equalities"],with_equality=int(row["equalities"]>0),
                              fit_1024=int(len(ids)<1024),fit_512=int(len(ids)<512)))
    with (dest/(split+".jsonl")).open("w") as meta:
        for row in rows:
            meta.write(json.dumps(row)+"\n")
    packed = np.memmap(dest/(split+".bin"),mode="r",dtype="<u2")
    for pos in range(0,len(packed),32768):
        check(not overlap(packed[pos:pos+32780],refs),"packed overlap")
    return dict(stats,topics=topics,packed_ids=len(packed))


def build(dest):
    certificates()
    refs = references()
    enc = tiktoken.get_encoding("gpt2")
    dest.mkdir()
    indexes,rejected = select(dest,refs,enc)
    print("filtered",rejected,flush=True)
    stats = {s:pack(dest,s,v,enc,refs) for s,v in indexes.items()}
    check(sum(s["proofs"] for s in stats.values())+sum(rejected.values())==26039,"missing theorem")
    (dest/"LICENSE").write_bytes((SRC/"LICENSE").read_bytes())
    report = dict(revision=REV,source_sha256=SOURCE,verifier_sha256=CHECKER,
        trace_sha256=TRACE,official_proofs=40413,replayed=26039,rejected=rejected,
        tokenizer="gpt2",eos=50256,dtype="<u2",splits=stats,books_manifest=BOOKS,
        files={p.name:sha(p) for p in sorted(dest.iterdir())})
    print(stats,flush=True)
    (dest/"manifest.json").write_text(json.dumps(report,sort_keys=True,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("dest",type=Path)
    build(parser.parse_args().dest)
