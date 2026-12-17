"""Compute a paired decision using the saved per-group losses, never model weights."""
import json
import sys
from pathlib import Path

import numpy as np


def decide_single(report):
    root = Path(__file__).resolve().parents[1]/"docs/results/wide-research"
    active = json.loads((root/"active.json").read_text())
    corpus = json.loads((root/"academic.json").read_text())
    if report["parent"]!=active["sha256"] or corpus!=report["corpus"]:
        raise ValueError("unrecognized input")
    nparams = {"loop":640,"memory":8429568}[report["arm"]]
    if report["trainable"]!=nparams or report["parameters"]!=active["parameters"]+nparams:
        raise ValueError("unexpected trainable parameter count")
    if not 0<report["trace"][-1][1]<1800 or report["trace"][-1][0]!=128:
        raise ValueError("incomplete run")
    offsets = np.random.default_rng(1413).permutation((corpus["tokens"]-1)//1024)[:1024]*1024
    if report["starts"]!=offsets.tolist():
        raise ValueError("different windows")
    # The same frozen backbone is the control, evaluated with the module bypassed.
    trial = dict(report,corpus=dict(corpus,dev_groups=128),trace=[[128,report["trial_time"]]])
    base = dict(trial,arm="base",final=trial["initial"],trace=[[128,report["base_time"]]])
    return decide(base,trial)


def decide(base, trial):
    if base["arm"]!="base" or trial["arm"] not in ("loop","memory"):
        raise ValueError("unexpected comparison")
    for key in ["parent","corpus","seed","starts","tokens","gpu"]:
        if base[key]!=trial[key]:
            raise ValueError("unmatched "+key)
    n = base["corpus"]["dev_groups"]
    if (n<128 or base["tokens"]!=1048576 or len(set(base["starts"]))!=1024
            or base["corpus"]["policy"]!="academic-ccby-v1" or base["seed"]!=1413):
        raise ValueError("data mismatch")
    for item in [base,trial]:
        if item["trace"][-1][0]!=128 or not 0<item["trace"][-1][1]<3600:
            raise ValueError("invalid timing")
        for stage in ("initial","final"):
            for split,size in (("edu",n),("wiki",20)):
                scores = np.array(item[stage][split])
                if scores.shape!=(size,) or not np.isfinite(scores).all():
                    raise ValueError("invalid scores")
        if abs(np.mean(item["initial"]["wiki"])-3.08991305828)>.01:
            raise ValueError("baseline changed")
    for split in ("edu","wiki"):
        if not np.allclose(base["initial"][split],trial["initial"][split],atol=1e-5,rtol=0):
            raise ValueError("failed identity check")
    advantage = np.array(base["final"]["edu"])-np.array(trial["final"]["edu"])
    ci = np.quantile(np.random.default_rng(1413).choice(advantage,(10000,n)).mean(1),[.025,.975])
    tax = np.mean(trial["final"]["wiki"])-np.mean(base["initial"]["wiki"])
    cost = trial["trace"][-1][1]/base["trace"][-1][1]
    improve = np.mean(trial["initial"]["edu"])-np.mean(trial["final"]["edu"])
    passes = advantage.mean()>=.005 and ci[0]>0 and tax<=.03 and cost<=1.70 and improve>0
    return dict(arm=trial["arm"],advantage=float(advantage.mean()),interval=ci.tolist(),
                wiki_increase=float(tax),time_ratio=cost,improvement=float(improve),
                replicate=bool(passes))


if __name__=="__main__":
    print(json.dumps(decide_single(json.loads(Path(sys.argv[1]).read_text())),indent=2))
