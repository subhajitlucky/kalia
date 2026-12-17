"""Selection stage embedded in the offline Kaggle replay job."""
from collections import Counter
import re
import shutil


def eligible(text):
    # Ignore declarations with ambiguous top-level proof boundaries.
    head, _, body = text.partition(":=")
    if not body or "let " in head or len(body.split()) < 45:
        return False
    if len(body) < len(text)*.5 or len(body.splitlines()) < 5:
        return False
    steps = re.findall(r"\b(?:have|suffices|obtain|choose|calc|induction|cases|rcases|by_cases|by_contra|contrapose|refine|split|constructor|ext|use|specialize|rintro|existsi)\b|\.{3}\s*=",body)
    return (len(steps) >= 2 and
            bool(re.search(r"\b(?:have|suffices|obtain|choose|calc|induction|cases|rcases|by_cases|by_contra|contrapose|specialize)\b", body)) and
            bool(re.search(r"\b(?:rw|rwa|simp|simpa|apply|exact|refine|trans|using|from|calc|linarith|ring|convert)\b|⟨", body)))


def strict_build(train, manifest, previous):
    out = Path("/kaggle/working/lean-strict")
    out.mkdir()
    require(manifest == PINNED, "unrecognized parent")
    for name, expected in manifest["files"].items():
        source = train.with_name(name)
        require(digest(source.read_bytes()) == expected, name)
        if not name.startswith("train."):
            shutil.copyfile(source, out/name)
    old = {r["name"] for r in previous}
    binary = train.with_suffix(".bin").read_bytes()
    topics = Counter()
    modules = set()
    seen = set()
    kept = []
    with (out/"train.bin").open("wb") as stream, (out/"train.jsonl").open("w") as index:
        for row in map(json.loads,train.read_text().splitlines()):
            if not eligible(row["text"]):
                continue
            require(row["split"]=="train" and row["name"] not in seen, "duplicate or wrong split")
            require(digest(row["text"].encode())==row["sha256"], "invalid record")
            seen.add(row["name"])
            modules.add(row["file"])
            start, n = row["offset"]*2, row["length"]
            chunk = binary[start:start+2*(n+1)]
            require(len(chunk)==2*(n+1) and chunk[-2:]==(50256).to_bytes(2,"little"),"EOS")
            row["offset"]=stream.tell()//2
            stream.write(chunk)
            index.write(json.dumps(row,ensure_ascii=False)+"\n")
            topics[row["topic"]]+=n
            kept.append(row)
    # Independently compare every packed range with its original by name.
    parent = {r["name"]:r for r in map(json.loads,train.read_text().splitlines())}
    packed = (out/"train.bin").read_bytes()
    pos = 0
    for row in map(json.loads,(out/"train.jsonl").read_text().splitlines()):
        original=parent[row["name"]]
        off=original["offset"]*2
        size=2*(original["length"]+1)
        require(row==dict(original,offset=pos//2) and packed[pos:pos+size]==binary[off:off+size],"pack mismatch")
        pos+=size
    require(pos==len(packed)==2*(sum(topics.values())+len(kept)), "size")
    require(not modules.intersection(r["file"] for r in map(json.loads,(out/"dev.jsonl").read_text().splitlines())), "dev leak")
    pool=[r for r in kept if r["name"] not in old]
    sampled=random.Random(5303).sample(pool,40)
    require(not old.intersection(r["name"] for r in sampled), "repeat")
    sample="\n\n".join(f"{i}. {r['name']}\n{r['text']}" for i,r in enumerate(sampled,1))
    (out.parent/"review.txt").write_text(sample)
    stats=dict(records=len(kept), tokens=sum(topics.values()),topics=topics,modules=len(modules),
               calc=sum(bool(re.search(r"\bcalc\b",r["text"])) for r in kept))
    info=dict(parent_train=manifest["files"]["train.jsonl"],certificate=manifest["certificate"],
              stats=dict(train=stats,dev=manifest["stats"]["dev"]),seed=5303,review_pool=len(pool),
              review_sha256=digest(sample.encode()),threshold=38,tokenizer="gpt2",dtype="<u2",eos=50256,
              files={p.name:digest(p.read_bytes()) for p in out.iterdir()})
    (out/"manifest.json").write_text(json.dumps(info,indent=2,sort_keys=True))
    print("Strict build",stats,"review pool",len(pool),flush=True)
    return sampled
