"""Deterministic text-only curation. No model inference."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import tarfile

import numpy as np
import pyarrow.parquet as pq
import tiktoken
from tools.foundation_eval import ktok
from tools.foundation_tasks import probes
from tools.wide_corpus import sha, shingles

ROOT=Path("out/step4-data")
REV="b494f5935c92951e75597bfe1c8b1f3112fec270"
HASHES={
    "attribution.json":"ca035deca937d7cc2a02c656e5057e547e5820f06f7751ef618321b37e57ae19",
    "python.tgz":"dcf6ed640321fe824761cb53663f23a7ba00fa76c88129783975b91b2aea903f",
    "academic.bin":"812c241f93196b48e6612cbaf43deb290554878529c07bf3a78fe5004fd91e00",
    "wiki.parquet":"204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c",
}


def prose(source):
    """Keep only contiguous explanatory paragraphs. Never execute source examples."""
    for block in re.split(r"\n\s*\n",source):
        s=" ".join(block.split())
        if not re.match(r"[A-Z][A-Za-z]+ ",s) or len(s)<155:
            continue
        s=re.sub(r":(?:py:|c:)?[\w-]+:`~?([^`]+)`",r"\1",s)
        s=s.replace("`","").replace("**","")
        s=re.sub(r"\*([\w.]+)\*",r"\1",s)
        if (s[-1] not in ".!?" or re.search(r"https?://|>>>|\.\. |\|\w+\||@|:ref:|\ufffd|\\|<[^>]*>",s)
                or sum(c.isalpha() for c in s)/len(s)<.66):
            continue
        yield s


def manual():
    texts={}
    with tarfile.open(ROOT/"python.tgz") as archive:
        (ROOT/"LICENSE").write_bytes(archive.extractfile("cpython-"+REV+"/LICENSE").read())
        for item in archive:
            name=item.name.split("/",1)[-1]
            if not re.fullmatch(r"Doc/(tutorial|reference|howto|library)/[\w-]+\.rst",name):
                continue
            if re.search("crypt|telnet|ssl|socket|pickle|ftplib|smtplib|urllib|http|security",name):
                continue
            groups=list(prose(archive.extractfile(item).read().decode()))
            if groups:
                texts[name]=groups
    return texts


def academic(enc):
    meta=[r for r in json.loads((ROOT/"attribution.json").read_text()) if not r["held"]]
    tok=ktok()
    ids=np.fromfile(ROOT/"academic.bin",dtype="<u2")
    docs=np.split(ids,np.flatnonzero(ids==0)+1)[:-1]
    assert len(meta)==len(docs)==15805
    groups={}
    reserved=0
    for i in np.random.default_rng(741).permutation(len(docs)):
        r=meta[i]
        text=tok.decode(docs[i][:-1].tolist(),skip_special_tokens=False)
        assert text.startswith(r["title"]+"\n\n")
        if reserved<1536 and len(enc.encode_ordinary(text.split("\ufffd")[0]))>=256:
            reserved+=1
            continue
        if r["license"]!="https://creativecommons.org/licenses/by/4.0/" or r["updated"]>="2022":
            continue
        if (r["subject"] not in ("math","stat","cs","physics","astro-ph","cond-mat","quant-ph")
                or re.search(r"[$@\\]|\ufffd|\b(malware|attack|vulnerabilit\w*|exploit\w*|pathogen|virus|weapon\w*)\b",text,re.I)):
            continue
        if len(enc.encode_ordinary(text))>=155:
            groups[r["id"]]=([text],r)
        if len(groups)>=1200 and reserved==1536:
            break
    assert reserved==1536
    return groups


def main(confirm=False):
    enc=tiktoken.get_encoding("gpt2")
    for name,h in HASHES.items():
        assert sha(ROOT/name)==h
    rng=random.Random(4100)
    wiki="".join(pq.read_table(ROOT/"wiki.parquet")["text"].to_pylist())
    used=shingles(wiki)
    for q in probes():
        used.update(shingles(q["prompt"]))
    ids=enc.encode_ordinary(wiki)
    data={"wiki":[ids[i:i+129] for i in np.linspace(101,len(ids)-181,32,dtype=int)]}
    previous={}
    if confirm:
        from tools.step4_design import DIGEST
        assert sha(ROOT/"rows.npz")==DIGEST
        previous=json.loads((ROOT/"provenance.json").read_text())
        with np.load(ROOT/"rows.npz") as old:
            for name in old.files:
                if name!="wiki":
                    for row in old[name]:
                        used.update(shingles(enc.decode(row[1:].tolist())))
            data["prior"]=old["wiki"]
        starts=np.linspace(101,len(ids)-181,32,dtype=int)
        data["wiki"]=[ids[i:i+129] for i in [*(starts[:-1]+1500),starts[-1]-1500]]
        rng.seed(4200)
    provenance={}
    reviews={}
    for domain,source in [("manual",{k:(v,{}) for k,v in manual().items()}),("research",academic(enc))]:
        keys=sorted(source)
        rng.shuffle(keys)
        held,train=[],[]
        counts=Counter()
        records=[]
        prior=previous.get(domain,[])
        excluded={r["key"] for r in prior}
        authors={r.get("authors",r["key"]).split(",")[0].split(" and ")[0].casefold().strip() for r in prior}
        for key in keys:
            texts,r=source[key]
            author=r.get("authors",key).split(",")[0].split(" and ")[0].casefold().strip()
            if key in excluded or author in authors:
                continue
            windows=[]
            buf=[]
            for paragraph in texts:
                buf.append(paragraph)
                tokens=enc.encode_ordinary("\n\n".join(buf))
                if len(tokens)<128:
                    continue
                buf=[]
                window=tokens[:128]
                decoded=enc.decode(window)
                grams=shingles(decoded)
                if "\ufffd" in decoded or len(grams)<45 or not grams.isdisjoint(used):
                    counts["filtered_windows"]+=1
                    continue
                if enc.encode_ordinary(decoded)!=window:
                    continue
                windows.append(window)
                used.update(grams)
                if len(held)<64 or len(windows)>=6:
                    break
            if not windows:
                continue
            authors.add(author)
            split="held" if len(held)<64 else "train"
            target=held if split=="held" else train
            for window in windows:
                if len(target)==384:
                    break
                target.append([50256]+window)
                records.append(dict(key=key,split=split,**r))
            if len(train)==384 or (confirm and len(held)==64):
                break
        print(domain,len(held),len(train),len(authors),counts)
        if confirm:
            assert len(held)==64
            data[domain+"_held"]=held
            provenance[domain]=records
            reviews[domain]=[[i,r["key"],enc.decode(held[i][1:])] for i,r in enumerate(records)]
            continue
        assert len(held)==64 and len(train)==384
        data[domain]=train
        data[domain+"_held"]=held
        provenance[domain]=records
        sample=rng.sample(range(len(train)),40)
        reviews[domain]=[[i,records[64+i]["key"],enc.decode(train[i][1:])] for i in sample]
    if confirm:
        (ROOT/"confirm-provenance.json").write_text(json.dumps(provenance))
        (ROOT/"confirm-review.json").write_text(json.dumps(reviews))
        np.savez_compressed(ROOT/"confirm.npz",**{k:np.array(v,dtype="<u2") for k,v in data.items()})
        print(sha(ROOT/"confirm.npz"))
        return
    np.savez_compressed(ROOT/"rows.npz",**{k:np.array(v,dtype="<u2") for k,v in data.items()})
    (ROOT/"review.json").write_text(json.dumps(reviews))
    (ROOT/"provenance.json").write_text(json.dumps(provenance))
    print(sha(ROOT/"rows.npz"))


if __name__=="__main__":
    import sys
    main("--confirm" in sys.argv)
