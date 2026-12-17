"""Kaggle CPU only. Build private, deterministic K-Tok training shards."""
import hashlib
import json
from collections import Counter
from pathlib import Path
import re
import time
from urllib.parse import urlsplit

REV = "87f09149ef4734204d70ed1d046ddc9ca3f2b8f9"
SOURCE = "data/CC-MAIN-2013-20/train-00013-of-00014.parquet"
DIGEST = "71c607b1a2bc3cd304009b5601ac662041af1e0879506fd360c47d32de967d56"
TOKENIZER = "0b909069ec48d67678b7bf015bf8c58818de9f94ce59d54705b2372f1cdb9a5b"
TARGET = 4 * 1024 * 1024
NDEV = 256


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def classify(url, text):
    host = (urlsplit(url).hostname or "").lower().removeprefix("www.")
    if not host or "wikipedia.org" in host or len(text) < 1500 or len(text) > 50000:
        return None
    words = re.findall(r"\w+", text.casefold())
    if len(words) < 300 or len(set(words)) < 100:
        return None
    key = hashlib.sha256(" ".join(words).encode()).hexdigest()
    return host, key, int(hashlib.sha256(host.encode()).hexdigest()[:8], 16) % 5 == 0


def quality(row):
    if not row["text"] or row["int_score"] != 5 or row["language_score"] < .9:
        return False
    text = row["text"]
    if re.search(r"(?i)subscribe now|add to cart|all rights reserved|click here|"
                 r"sign up|share this|privacy policy|javascript|cookie policy|"
                 r"follow us|@\w+\.|\ufffd|https?://|www\.|<[^>]{1,30}>",text):
        return False
    if re.search(r"(?i)primary school|elementary school|kindergarten|"
                 r"worksheets?|lesson plan|classroom activities|printable|"
                 r"for kids|grade [1-8]\b|grades [1-8]\b|answer key",text):
        return False
    if sum(c.isalpha() for c in text)/len(text) < .65:
        return False
    lines = [l.strip() for l in text.splitlines() if l.strip()]
    return (len(set(lines)) >= .95*len(lines)
            and sum(len(l) for l in lines if len(l)>100) >= .75*len(text)
            and len(re.findall(r"[.!?] +[A-Z]", text)) >= 8)


def depth(text):
    # Prefer explanations, worked examples and technical reasoning.
    patterns = [r"therefore|consequently|as a result|it follows|hence",
                r"for example|for instance|consider the|suppose|to illustrate",
                r"equation|theorem|derivative|integral|proof|algorithm|variable|matrix",
                r"experimental|hypothesis|evidence|mechanism|theory|analysis",
                r"molecular|chemical|electromagnetic|energy|genetic|cellular|atomic",
                r"distribution|probability|statistical|estimat|variance|measurement",
                r"function|parameter|coefficient|proportion|calculate|compute"]
    return sum(bool(re.search(p,text,re.I)) for p in patterns)


def shingles(text):
    words = re.findall(r"\w+",text.casefold())
    return {hashlib.blake2b(" ".join(words[i:i+13]).encode(),digest_size=8).digest()
            for i in range(len(words)-12)}


def main():
    import numpy as np
    import pyarrow.parquet as pq
    import requests
    from tokenizers import Tokenizer

    root = Path("/kaggle/working")
    tokenizer = Path("docs/results/ktok-v0/ktok_32k.json")
    assert sha(tokenizer) == TOKENIZER
    tok = Tokenizer.from_file(str(tokenizer))
    raw = Path("edu.parquet")
    for attempt in range(3):
        try:
            with requests.get(f"https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/resolve/{REV}/{SOURCE}",
                              stream=True, timeout=(30, 120)) as resp, raw.open("wb") as f:
                resp.raise_for_status()
                for chunk in resp.iter_content(4*1024*1024):
                    f.write(chunk)
            if sha(raw) != DIGEST:
                raise ValueError("Parquet digest mismatch")
            break
        except (requests.RequestException, ValueError):
            if attempt == 2:
                raise
            time.sleep(4)
    print("verified source", flush=True)
    import random
    import pyarrow.compute as pc
    from tools.train_150m_wide_session import download, SHARDS
    name = "validation-00000-of-00001"
    download(name,SHARDS[name],Path("wiki.parquet"))
    wiki = "".join(pq.read_table("wiki.parquet",columns=["text"])["text"].to_pylist())
    blocked = shingles(wiki)
    counts = Counter()
    candidates = []
    cols = ["url","text","language_score","int_score"]
    for batch in pq.ParquetFile(raw).iter_batches(batch_size=2048, columns=cols):
        counts["source_rows"] += batch.num_rows
        for row in batch.filter(pc.equal(batch.column("int_score"),5)).to_pylist():
            if row["int_score"] != 5:
                continue
            counts["score5"] += 1
            if quality(row):
                candidates.append(row)
    print("quality candidates",len(candidates),counts,flush=True)
    rng = random.Random(1413)
    rng.shuffle(candidates)
    candidates.sort(key=lambda r: depth(r["text"]),reverse=True)
    dev, hosts, evidence, used = [], Counter(), [], set()
    count = docs = 0
    train = root/"edu.bin"
    with train.open("wb") as f:
        for row in candidates:
            level = depth(row["text"])
            if level < 2:
                break
            try:
                meta = classify(row["url"],row["text"])
            except ValueError:
                continue
            if not meta:
                continue
            host,key,held = meta
            if (held and (hosts[host] or len(dev)==NDEV)) or (not held and (hosts[host]>=8 or count>=TARGET)):
                continue
            ids = tok.encode(row["text"]).ids
            if len(ids)<512 or len(ids)>8192 or 0 in ids or (held and len(ids)<1025):
                continue
            grams = shingles(row["text"])
            if not grams.isdisjoint(blocked) or len(grams)<.65*len(ids):
                continue
            if not grams.isdisjoint(used):
                counts["overlap_rejected"] += 1
                continue
            used.update(grams)
            counts["depth_"+str(level)] += 1
            hosts[host]+=1
            if held:
                dev.append(ids[:1025])
            else:
                np.asarray(ids+[0],dtype="<u2").tofile(f)
                count+=len(ids)+1
                docs+=1
                evidence.append([host,key,row["text"][:380]])
            if count>=TARGET and len(dev)==NDEV:
                break
    print("accepted",count,docs,len(dev),flush=True)
    val = root/"edu-dev.bin"
    np.asarray(dev,dtype="<u2").tofile(val)
    manifest = dict(source=SOURCE,revision=REV,digest=DIGEST,tokenizer=TOKENIZER,
                    docs=docs,tokens=count,dev_hosts=len(dev),int_score=5,
                    min_language_score=.9,hosts=len(hosts),max_docs_per_host=max(hosts.values(),default=0),
                    counts=dict(counts),train_sha=sha(train),dev_sha=sha(val))
    (root/"edu.json").write_text(json.dumps(manifest,indent=2))
    (root/"audit.json").write_text(json.dumps(rng.sample(evidence,min(40,docs))))
    (root/"keys.json").write_text(json.dumps([r[:2] for r in evidence]))
    print(manifest,flush=True)


if __name__ == "__main__":
    main()
