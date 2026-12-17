"""Fail closed on unreviewed or modified local textbook shards."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import tiktoken

from tools.step5_refs import DOC, sha


def verify(folder):
    review = json.loads((DOC/"review.json").read_text())
    manifest_file = folder/"manifest.json"
    if review["manifest"] != sha(manifest_file):
        raise ValueError("unreviewed manifest")
    report = json.loads(manifest_file.read_text())
    for name,digest in report["files"].items():
        if sha(folder/name) != digest:
            raise ValueError("corrupt file "+name)
    if sha(folder/"books.json") != sha(DOC/"books.json"):
        raise ValueError("changed attribution")
    if sha(DOC/"inputs.json") != report["excluded"]["lock"]:
        raise ValueError("changed exclusions")
    books = {b["repo"]:b for b in json.loads((folder/"books.json").read_text())}
    enc = tiktoken.get_encoding("gpt2")
    seen = set()
    for split in ("dev","train"):
        data = np.memmap(folder/(split+".bin"),dtype="<u2",mode="r")
        cursor = 0
        with (folder/(split+".jsonl")).open() as records:
            for line in records:
                row = json.loads(line)
                book = books[row["repo"]]
                stop = cursor+row["length"]
                text = row["text"]
                key = hashlib.sha256(text.encode()).hexdigest()
                if (key in seen or key!=row["sha256"] or cursor!=row["offset"] or
                    book["split"]!=split or row["book"] not in book["books"] or
                    stop>=len(data) or data[stop]!=enc.eot_token or
                    data[cursor:stop].tolist()!=enc.encode_ordinary(text)):
                    raise ValueError("invalid record or boundary")
                seen.add(key)
                cursor = stop+1
        if cursor!=len(data) or not cursor:
            raise ValueError("trailing data or empty split")
        print(split,cursor,"tokens including EOS")
    for repo in books:
        samples = json.loads((folder/(repo+".review.json")).read_text())
        passed = review["substantive"][repo]
        if len({s["sha256"] for s in samples if s["sha256"] in seen})!=40 or not 36<=passed<=40:
            raise ValueError("insufficient sample review")
    print("Verified first textbook shard only. No training scheduled.")


if __name__=="__main__":
    verify(Path(sys.argv[1]))
