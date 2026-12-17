"""Verify saved CPU report, recomputing every metric without loading model weights."""
import json
import math
from pathlib import Path
import sys

if __package__:
    from .x64_consolidate import ARMS, SOURCES, select
else:
    from x64_consolidate import ARMS, SOURCES, select


def verify(report):
    expected=json.loads(json.dumps({"sources":SOURCES,"arms":ARMS}))
    if any(report[k]!=v for k,v in expected.items()):
        raise ValueError("checkpoint or coefficient mismatch")
    if set(report["changed"])!={"blocks.37.attn.qkv.weight","blocks.37.attn.proj.weight"}:
        raise ValueError("unexpected equation update")
    verified={}
    for label in ARMS:
        rows=report["rows"][label]
        for task,size in (("qa",20),("wiki",20),("arithmetic",64),("signs",80)):
            if len(rows[task])!=size or any(not math.isfinite(x) or x<0 for x in rows[task]):
                raise ValueError("invalid row data")
        signs=rows["signs"]
        if not set(signs)<= {0,1}:
            raise ValueError("incorrect binary scoring")
        metrics={k:sum(rows[k])/len(rows[k]) for k in ("qa","wiki","arithmetic")}
        metrics.update(signs=sum(signs),groups=sum(sum(signs[i:i+4])==4 for i in range(0,80,4)))
        if report["results"][label]!=metrics:
            raise ValueError("metric mismatch")
        verified[label]=metrics
    winner=select(verified)
    if report["winner"]!=winner or (winner!="base" and len(report.get("sha256",""))!=64):
        raise ValueError("invalid selection")
    return winner


if __name__=="__main__":
    print(verify(json.loads(Path(sys.argv[1]).read_text())))
