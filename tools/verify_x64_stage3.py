"""Validate paired results and integrity records from a private Kaggle run."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from tools.foundation_eval import CHECKPOINTS, ACAD
from tools.x64_decision import decide


def verify(folder):
    integrity=json.loads((folder/"integrity.json").read_text())
    source=CHECKPOINTS["original"][2]
    if integrity!={"unchanged":True,"source":source,"params":147803904}:
        raise ValueError("missing backbone integrity")
    corpus=json.loads((Path(__file__).resolve().parents[1]/"docs/results/wide-research/academic.json").read_text())
    runs={}
    for arm in ["loop","memory"]:
        for seed in [1415,1416]:
            name=f"{arm}-{seed}"
            path=folder/(name+".json")
            if seed==1416 and not runs[f"{arm}-1415"]["decision"]["passed"]:
                if path.exists():
                    raise ValueError("unexpected second seed")
                continue
            r=json.loads(path.read_text())
            if (r["arm"],r["seed"],r["parent"],r["training_sha"],r["dev_sha"])!=(arm,seed,source,corpus["train_sha"],ACAD):
                raise ValueError("source mismatch")
            phase=seed-1415
            ids=np.random.default_rng(seed).permutation(512 if not phase else 1024)+512*phase
            if hashlib.sha256(ids[:4*r["steps"]].tobytes()).hexdigest()!=r["order_sha"]:
                raise ValueError("training sample mismatch")
            if r["decision"]!=decide(r) or not 0<r["seconds"]<=3600 or len(r["delta_sha"])!=64:
                raise ValueError("invalid result")
            if phase and r["steps"]<256 and r["seconds"]<r["budget"]:
                raise ValueError("premature stop")
            runs[name]=r
    for seed in (1415,1416):
        rows=[r for r in runs.values() if r["seed"]==seed]
        if len(rows)==2 and (rows[0]["off"]!=rows[1]["off"] or rows[0]["device"]!=rows[1]["device"]):
            raise ValueError("different baseline")
        if seed==1416 and any(r["budget"]!=min(runs[a+"-1415"]["seconds"] for a in ("loop","memory")) for r in rows):
            raise ValueError("unmatched replication time")
    return {name:r["decision"] for name,r in runs.items()}


if __name__=="__main__":
    print(json.dumps(verify(Path(sys.argv[1])),indent=2))
