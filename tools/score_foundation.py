"""Regrade and compare saved predictions. No model or network access."""
import json
from pathlib import Path
import sys

import numpy as np

from tools.foundation_tasks import probes, correct
from tools.foundation_eval import CHECKPOINTS

DOMAINS = ("wiki","academic")
TASKS = ("arithmetic","comparison","facts","instruction","reading")


def validate(r, name, ref):
    if r["arm"]!=name or r["sha"]!=CHECKPOINTS[name][2] or r["params"]!=(150272640 if name=="wide" else 147803904):
        raise ValueError("unexpected checkpoint")
    if r["device"]!=ref["device"] or r["torch"]!=ref["torch"]:
        raise ValueError("environment mismatch")
    if len(r["seconds"])!=3 or not all(np.isfinite(x) and x>0 for x in
            [*r["seconds"],r["peak_rss_kib"],r["wiki_seconds"],r["academic_seconds"]]):
        raise ValueError("invalid timing or memory")
    for d in DOMAINS:
        rows=r["texts"][d]
        if len(rows)!=128 or len(set(a["key"] for a in rows))!=128:
            raise ValueError("invalid text sample")
        for a,b in zip(rows,ref["texts"][d]):
            if ((a["key"],a["bytes"])!=(b["key"],b["bytes"]) or a["bytes"]<=250
                    or not 0<a["tokens"]<=1024 or not np.isfinite(a["bits"]) or a["bits"]<=0):
                raise ValueError("unaligned text or invalid loss")
    if len(r["answers"])!=160:
        raise ValueError("missing answers")
    for i,(a,b) in enumerate(zip(r["answers"],probes())):
        if (a["index"]!=i or any(a[k]!=v for k,v in b.items())
                or a["ok"]!=correct(a["raw"],b["gold"])):
            raise ValueError("unmatched prompt or score")


def summarize(r,indices):
    estimates={}
    for domain in DOMAINS:
        rows=r["texts"][domain]
        bits=np.array([a["bits"] for a in rows])
        size=np.array([a["bytes"] for a in rows])
        ix=indices[domain]
        estimates[domain]=np.r_[bits.sum()/size.sum(),bits[ix].sum(1)/size[ix].sum(1)]
    estimates["bpb"]=(estimates["wiki"]+estimates["academic"])/2
    for task in TASKS:
        hits=np.array([a["ok"] for a in r["answers"] if a["task"]==task])
        estimates[task]=np.r_[hits.mean(),hits[indices[task]].mean(1)]
    estimates["accuracy"]=np.mean([estimates[k] for k in TASKS],axis=0)
    total=sum(a["bytes"] for d in DOMAINS for a in r["texts"][d])
    points={k:float(v[0]) for k,v in estimates.items()}
    points.update(bytes_per_second=total/(r["wiki_seconds"]+r["academic_seconds"]),
                  tokens_per_second=64/float(np.median(r["seconds"])),
                  peak_rss_mib=r["peak_rss_kib"]/1024)
    return points,estimates


def compare(a,b):
    delta={k:a[k]-b[k] for k in a}
    intervals={k:dict(change=float(v[0]),ci95=np.quantile(v[1:],[.025,.975]).tolist(),
                      ci975=np.quantile(v[1:],[.0125,.9875]).tolist()) for k,v in delta.items()}
    worst=min(TASKS,key=lambda k:delta[k][0])
    safe=max(delta[d][0] for d in DOMAINS)<=.03 and delta[worst][0]>=-2/32
    bp=intervals["bpb"]
    acc=intervals["accuracy"]
    lang=bp["change"]<=-.02 and bp["ci975"][1]<0 and acc["change"]>=-.02
    generation=acc["change"]>=.05 and acc["ci975"][0]>0 and bp["change"]<=.01
    return dict(deltas=intervals,worst=worst,qualifies=bool(safe and (lang or generation)))


def score(reports):
    rng=np.random.default_rng(2512)
    indices={k:rng.integers(n,size=(10000,n)) for k in (*DOMAINS,*TASKS)
             for n in [128 if k in DOMAINS else 32]}
    results,draws={},{}
    for name in CHECKPOINTS:
        validate(reports[name],name,reports["original"])
        results[name],draws[name]=summarize(reports[name],indices)
    contrasts={a+"_vs_"+b:compare(draws[a],draws[b]) for a,b in [
        ("consolidated","original"),("wide","original"),("wide","consolidated")]}
    return dict(results=results,contrasts=contrasts)


if __name__=="__main__":
    folder=Path(sys.argv[1])
    reports={n:json.loads((folder/(n+".json")).read_text()) for n in CHECKPOINTS}
    print(json.dumps(score(reports),indent=2,allow_nan=False))
