"""Training-only offsets for high proof-body density. No additional token copies."""
from collections import Counter
import json
from pathlib import Path
import sys
from tools.step5_math import check, digest, sha, tiktoken, np

PARENT = "fc1cfcdcc2208276f1088338434b0d63c6c5d7ece85b3a54d6efba1fd33e7978"


def bounds(ids,enc):
    text = enc.decode(ids,errors="strict")
    prefix,body = text.split("\nProof\n")
    first = len(enc.encode_ordinary(prefix+"\nProof\n"))
    check(enc.decode(ids[first:])==body,"token boundary error")
    return first, len(body.splitlines())


def priority(folder,dest):
    check(sha(folder/"manifest.json")==PARENT,"unaudited release")
    meta = json.loads((folder/"manifest.json").read_text())
    for key in ["train.bin","train.jsonl"]:
        check(sha(folder/key)==meta["files"][key],"training data changed")
    data = np.memmap(folder/"train.bin",mode="r",dtype="<u2")
    enc = tiktoken.get_encoding("gpt2")
    totals = Counter()
    topics = Counter()
    seen = set()
    dest.mkdir()
    with (dest/"priority.jsonl").open("w") as out, (folder/"train.jsonl").open() as rows:
        for rec in map(json.loads,rows):
            start = rec["offset"]
            n = rec["length"]
            ids = data[start:start+n].tolist()
            first,steps = bounds(ids,enc)
            if steps<3 or 2*first>n:
                continue
            proof = digest(enc.decode(ids[first:]))
            if proof in seen:
                continue
            seen.add(proof)
            rec["proof_start"] = start+first
            out.write(json.dumps(rec,separators=(",",":"))+"\n")
            totals.update(dict(records=1,tokens=n,proof_tokens=n-first,steps=steps,
                               full=int(rec["steps"] is None)))
            topics[rec["topic"]]+=n
    result = dict(parent=PARENT,sha256=sha(dest/"priority.jsonl"),counts=totals,topics=topics)
    (dest/"priority.json").write_text(json.dumps(result,sort_keys=True,indent=2)+"\n")
    print(totals)


if __name__=="__main__":
    priority(Path(sys.argv[1]),Path(sys.argv[2]))
