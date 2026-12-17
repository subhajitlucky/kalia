"""Build private, attributed research-abstract shards on Kaggle CPU."""
from collections import Counter
import json
import random
from pathlib import Path
import hashlib
import re
from tools.wide_corpus import sha, shingles, TOKENIZER

LICENSE = "https://creativecommons.org/licenses/by/4.0/"
SOURCE = "Cornell-University/arxiv"
TARGET = 4194304
NDEV = 256


def screen(r):
    if (r.get("license") or "").replace("http://","https://") != LICENSE:
        return None
    if not "2010-01-01" <= r["update_date"] < "2022-01-01":
        return None
    cat = r["categories"].split()[0].split(".")[0]
    if cat not in ("math","cs","stat","physics","astro-ph","cond-mat","quant-ph","gr-qc","hep-th","hep-ph"):
        return None
    title = " ".join(r["title"].split())
    body = " ".join(r["abstract"].split())
    if not 110<=len(body.split())<=400 or not 14<=len(title)<=200:
        return None
    if (len(set(body.lower().split()))<70 or body.count("\\")>8 or body.count("$")%2
            or sum(c.isalpha() for c in body)/len(body)<.7 or len(re.findall(r"[.!?] [A-Z]",body))<3):
        return None
    if re.search(r"(?i)withdrawn|retracted|superseded|erratum|copyright|http[s]?:|www\.|"
                 r"\ufffd|\\begin|\\end\{|@|all rights reserved|arxiv:",body+" "+title):
        return None
    if len(re.findall(r"(?i)\b(the|is|are|of|for|and|in|with|we|our|that|by)\b",body))<12:
        return None
    author = r["authors_parsed"][0][0].casefold().strip()
    if not author:
        return None
    return cat,author,title,body


def main():
    import numpy as np
    import pyarrow.parquet as pq
    from tokenizers import Tokenizer
    from tools.train_150m_wide_session import download, SHARDS
    out = Path("/kaggle/working")
    raw, = Path("/kaggle/input").rglob("arxiv-metadata-oai-snapshot.json")
    tokenizer = Path("docs/results/ktok-v0/ktok_32k.json")
    assert sha(tokenizer)==TOKENIZER
    tok = Tokenizer.from_file(str(tokenizer))
    name = "validation-00000-of-00001"
    download(name,SHARDS[name],Path("wiki.parquet"))
    wiki = "".join(pq.read_table("wiki.parquet",columns=["text"])["text"].to_pylist())
    used = shingles(wiki)
    digest = hashlib.sha256()
    pool = []
    with raw.open("rb") as f:
        for line in f:
            digest.update(line)
            if b"creativecommons.org/licenses/by/4.0" not in line:
                continue
            r = json.loads(line)
            result = screen(r)
            if result:
                pool.append((result,r["id"],r["authors"],r["update_date"]))
    print("Screened",len(pool),digest.hexdigest(),flush=True)
    rng = random.Random(1413)
    rng.shuffle(pool)
    dev, dev_authors, authors, titles = [],set(),Counter(),set()
    records, audit, subjects = [],[],Counter()
    count=0
    train=out/"academic.bin"
    with train.open("wb") as f:
        for (cat,author,title,body),paper,by,date in pool:
            hold = int(hashlib.sha256(author.encode()).hexdigest()[:8],16)%10==0
            if hold and (len(dev)>=NDEV or author in dev_authors):
                continue
            if not hold and (count>=TARGET or authors[author]>=8):
                continue
            key = re.sub(r"\W","",title.casefold())
            if key in titles:
                continue
            text = title+"\n\n"+body
            ids = tok.encode(text).ids
            if 0 in ids or len(ids)>768 or len(ids)<160 or (hold and len(ids)<257):
                continue
            grams = shingles(text)
            if len(grams)<.8*len(text.split()) or not grams.isdisjoint(used):
                continue
            used.update(grams)
            titles.add(key)
            record = dict(id=paper,authors=by,title=title,updated=date,subject=cat,
                          url="https://arxiv.org/abs/"+paper,license=LICENSE,held=hold)
            if hold:
                dev.append(ids[:257])
                dev_authors.add(author)
            else:
                authors[author]+=1
                subjects[cat]+=1
                audit.append([paper,title,body])
                np.asarray(ids+[0],dtype="<u2").tofile(f)
                count+=len(ids)+1
            records.append(record)
            if count>=TARGET and len(dev)==NDEV:
                break
    val=out/"academic-dev.bin"
    np.asarray(dev,dtype="<u2").tofile(val)
    manifest = dict(source=SOURCE,source_sha=digest.hexdigest(),policy="academic-ccby-v1",
                    tokenizer=TOKENIZER,docs=len(audit),tokens=count,dev_groups=len(dev),
                    subjects=dict(subjects),license=LICENSE,eligible=len(pool),
                    train_sha=sha(train),dev_sha=sha(val))
    (out/"academic.json").write_text(json.dumps(manifest,indent=2))
    (out/"audit.json").write_text(json.dumps(rng.sample(audit,min(40,len(audit)))))
    (out/"attribution.json").write_text(json.dumps(records))
    print(manifest,flush=True)


if __name__=="__main__":
    main()
