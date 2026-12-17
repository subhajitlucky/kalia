"""Build private, reproducible CPU-only textbook candidates. No model calls."""
from collections import Counter
import hashlib
import json
import random
import re
import tarfile
import numpy as np
from tools.step5_refs import ROOT, RAW, DOC, LOCK, sha, tiktoken, window_hashes
from tools.step5_text import xml, passages, quality
from tools.wide_corpus import shingles

BOOKS = DOC / "books.json"


def modules(source, dest):
    key = source["repo"]
    path = RAW/(key+".tgz")
    if sha(path)!=source["sha256"]:
        raise ValueError(key)
    prefix = "osbooks-"+key+"-"+source["revision"]+"/"
    with tarfile.open(path) as archive:
        files = {}
        for member in archive:
            name = member.name.removeprefix(prefix)
            if name == "LICENSE" or name.endswith((".cnxml",".collection.xml")):
                if not member.isfile() or member.size>10_000_000 or name in files:
                    raise ValueError(name)
                files[name] = archive.extractfile(member).read()
        def read(name):
            return files[name]
        license_text = read("LICENSE")
        if not license_text.startswith(b"Attribution 4.0 International"):
            raise ValueError("unexpected license")
        (dest/(key+".LICENSE")).write_bytes(license_text)
        for book in source["books"]:
            col = xml(read("collections/"+book+".collection.xml"))
            meta = col.find("{*}metadata")
            if meta.findtext("{*}language")!="en" or not re.fullmatch(
                    r"https?://creativecommons\.org/licenses/by/4\.0/",meta.find("{*}license").get("url")):
                raise ValueError(book)
            for mod in col.findall(".//{*}module"):
                mid = mod.get("document")
                if not re.fullmatch("m[0-9]+",mid):
                    raise ValueError(mid)
                doc = xml(read("modules/"+mid+"/index.cnxml"))
                if doc.findtext("{*}metadata/{*}content-id")!=mid:
                    raise ValueError(mid)
                if any(not re.fullmatch(r"https?://creativecommons\.org/licenses/by/4\.0/",n.get("url",""))
                       for n in doc.findall(".//{*}license")):
                    raise ValueError("inconsistent module license")
                yield book,mid,doc


def overlap(ids, refs):
    windows = window_hashes(np.asarray(ids,dtype="<u2"))
    positions = np.searchsorted(refs,windows)
    return bool(np.any(refs[positions.clip(max=len(refs)-1)]==windows))


class Unique:
    def __init__(self):
        self.long = set()
        self.short = set()

    def accept(self,text):
        grams = shingles(text)
        words = re.findall(r"\w+",text.casefold())
        short = {hashlib.blake2b(" ".join(words[i:i+5]).encode(),digest_size=8).digest()
                 for i in range(len(words)-4)}
        if not grams.isdisjoint(self.long) or len(short & self.short)>=.3*len(short):
            return False
        self.short.update(short)
        self.long.update(grams)
        return True


def build(dest):
    idx = json.loads((ROOT/"references.json").read_text())
    if (idx["lock"]!=sha(LOCK) or idx["script"]!=sha(LOCK.parents[3]/"tools/step5_refs.py")
            or idx["sha256"]!=sha(ROOT/"references.bin") or not all(idx["counts"].values())):
        raise ValueError("rebuild reference index")
    refs = np.memmap(ROOT/"references.bin",dtype=np.uint64,mode="r")
    enc = tiktoken.get_encoding("gpt2")
    dest.mkdir()
    unique = Unique()
    stats = {}
    rows = {"train":[], "dev":[]}
    for source in json.loads(BOOKS.read_text()):
        key = source["repo"]
        split = source["split"]
        reasons, structures = Counter(),Counter()
        samples = []
        for book,mid,doc in modules(source,dest):
            # Reviewed source errors. Quarantine whole modules, including related examples.
            if mid in {"m58600", "m58730", "m64104"}:
                structures["quarantined_module"] += 1
                continue
            title = " ".join(doc.find("{*}title").itertext()).strip()
            if re.search(r"(?i)preface|appendix|answer key|bibliography|references|^introduction$|credits",title):
                continue
            for pos,(text,kind) in enumerate(passages(doc,enc,structures)):
                ids = enc.encode_ordinary(text)
                reason = quality(text,ids)
                if not reason and overlap(ids,refs):
                    reason = "evaluation_match"
                if not reason and not unique.accept(text):
                    reason = "duplicate"
                if reason:
                    reasons[reason]+=1
                    continue
                if enc.decode(ids)!=text or enc.eot_token in ids:
                    raise ValueError("token round trip")
                row = dict(repo=key,book=book,module=mid,passage=pos,kind=kind,
                           text=text,sha256=hashlib.sha256(text.encode()).hexdigest())
                samples.append(row)
                rows[split].append((row,ids))
        if len(samples)<40:
            raise ValueError((key,len(samples),reasons))
        # Retain the original random sample except for post-review exclusions.
        # Replace those rows uniformly from the remaining pool.
        rng = random.Random(5101)
        review = rng.sample(samples,40)
        excluded = {r["sha256"] for r in samples if r["module"]=="m58458" or re.search(
            r"exercise below|following exercise|exercise above|exercises below|see below|shown above",r["text"],re.I)}
        if excluded:
            reasons["post_review"]=len(excluded)
            samples=[r for r in samples if r["sha256"] not in excluded]
            rows[split]=[(r,ids) for r,ids in rows[split] if r["sha256"] not in excluded]
            review=[r for r in review if r["sha256"] not in excluded]
            review.extend(rng.sample([r for r in samples if r not in review],40-len(review)))
        (dest/(key+".review.json")).write_text(json.dumps(review,ensure_ascii=False))
        stats[key]=dict(split=split,count=len(samples),examples=sum(r["kind"]=="example" for r in samples),
                        tokens=sum(len(ids) for r,ids in rows[split] if r["repo"]==key),
                        rejections=reasons,blocks=structures)
        print(key,{k:v for k,v in stats[key].items() if k!="blocks"},flush=True)
    for split,records in rows.items():
        if not records:
            raise ValueError("empty split")
        random.Random(5102).shuffle(records)
        with (dest/(split+".jsonl")).open("w") as meta,(dest/(split+".bin")).open("wb") as out:
            for row,ids in records:
                row.update(offset=out.tell()//2,length=len(ids))
                meta.write(json.dumps(row,ensure_ascii=False)+"\n")
                out.write(np.array(ids+[enc.eot_token],dtype="<u2").tobytes())
        flat = np.fromfile(dest/(split+".bin"),dtype="<u2")
        for start in range(0,len(flat),32768):
            if overlap(flat[start:start+32768+12],refs):
                raise ValueError("packed benchmark match")
    (dest/"books.json").write_bytes(BOOKS.read_bytes())
    report = dict(tokenizer="gpt2",eos=enc.eot_token,dtype="<u2",review_seed=5101,
                  sources=stats,excluded=idx,files={f.name:sha(f) for f in sorted(dest.iterdir())})
    (dest/"manifest.json").write_text(json.dumps(report,indent=2,sort_keys=True))


if __name__=="__main__":
    import sys
    build(ROOT/sys.argv[1])
