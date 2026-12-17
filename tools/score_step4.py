"""Recompute the Step 4 decisions from the raw private pilot report."""
import json
from pathlib import Path
import sys
import numpy as np
from tools.step4_design import CONFIRM, RATES, SEEDS, NAMES, DIGEST, questions, parse
from tools.foundation_eval import CHECKPOINTS

RECIPES=[f"{mix}-{opt}" for mix in NAMES for opt in ("adam","muon")]
CONTROLS=["control-scale","control-loop"]


def matrix(data,cal=False,confirm=False):
    domains=(*NAMES,'wiki','prior') if confirm else (*NAMES,'wiki')
    values=np.asarray([data[k] for k in (NAMES if cal else domains)])
    if values.shape!=(2 if cal else len(domains),32) or not np.isfinite(values).all() or values.min()<=0:
        raise ValueError("invalid evaluation data")
    return values


def paired(gains):
    # Seeds share evaluation documents. Resample first within each domain,
    # retaining the pairing across training draws.
    mean=np.mean(gains,axis=0)
    rng=np.random.default_rng(4100)
    draws=np.mean([rng.choice(row,(10000,32)).mean(1) for row in mean[:2]],axis=0)
    return np.quantile(draws,[.025,.975]).tolist()


def answers(rows):
    if len(rows)!=32:
        raise ValueError("answer count mismatch")
    result={k:dict(parsed=0,correct=0) for k in ("arithmetic","roles")}
    for task,row in zip(questions(),rows):
        if any(task[k]!=row[k] for k in task) or parse(row["raw"])!=row["answer"]:
            raise ValueError("invalid generation")
        counts=result[task["task"]]
        counts["parsed"]+=int(row["answer"] is not None)
        counts["correct"]+=int(row["answer"]==task["gold"])
    return result


def score(report):
    if not report["restored"] or report["source"]!=CHECKPOINTS["original"][2] or report["data"]!=DIGEST:
        raise ValueError("source mismatch")
    confirm="confirmation" in report
    if confirm and (report["confirmation"]!=CONFIRM or report["rates"]!=RATES):
        raise ValueError("invalid confirmation")
    base=matrix(report["base"]["final"],confirm=confirm)
    target=matrix(report["base"]["cal"],True).mean()-.05
    summary=dict(base=base.mean(1).tolist(),target=float(target),device=report["device"],
                 recipes={},answers={} if confirm else {"base":answers(report["base"]["answers"])})
    gains={}
    recipes=["research-"+k for k in RATES] if confirm else RECIPES+CONTROLS
    if set(report["runs"])!={f"{seed}-{recipe}" for seed in SEEDS for recipe in recipes}:
        raise ValueError("wrong experimental arms")
    for recipe in recipes:
        control=recipe in CONTROLS
        draws=[]
        delta=[]
        for seed in SEEDS:
            run=report["runs"][f"{seed}-{recipe}"]
            trace=run["trace"]
            if [r["step"] for r in trace]!=([32] if control else [8,16,24,32]):
                raise ValueError("unexpected trajectory")
            if run["trainable"]!=(512 if control else 147803904):
                raise ValueError("wrong training scope")
            last=0
            reached=None
            for ck in trace:
                if not last<ck["seconds"]<7200:
                    raise ValueError("invalid timing")
                last=ck["seconds"]
                if matrix(ck["cal"],True).mean()<=target and reached is None:
                    reached=last
            g=base-matrix(run["final"],confirm=confirm)
            if confirm:
                summary["answers"][f"{seed}-{recipe}"]=answers(run["answers"])
            delta.append(g)
            draws.append(dict(seed=seed,seconds=last,reached=reached,
                              gain=g.mean(1).tolist(),mean_gain=float(g[:2].mean())))
            if control and seed==SEEDS[0]:
                summary["answers"][recipe]=answers(run["answers"])
        gains[recipe]=np.array(delta)
        ci=paired(delta)
        ok=not control and ci[0]>0 and all(d["reached"] is not None and d["mean_gain"]>=.05
                                          and min(d["gain"])>=-.03 for d in draws)
        summary["recipes"][recipe]=dict(draws=draws,ci=ci,eligible=ok,
            median=float(np.median([d["reached"] for d in draws])) if ok else None)
    eligible=[k for k,r in summary["recipes"].items() if r["eligible"]]
    summary["provisional"]=None
    if eligible:
        fastest=min(summary["recipes"][k]["median"] for k in eligible)
        near=[k for k in eligible if summary["recipes"][k]["median"]<=fastest*1.10]
        summary["provisional"]=max(near,key=lambda k:gains[k][:,:2].mean())
    if confirm:
        return summary
    difference=gains["control-loop"]-gains["control-scale"]
    ci=paired(difference)
    advantage=difference[:,:2].mean((1,2))
    summary["loop"]=dict(advantage=advantage.tolist(),ci=ci,
        qualifies=bool(advantage.min()>=.005 and ci[0]>0 and gains["control-loop"][:,2].mean(1).min()>=-.03))
    return summary


if __name__=="__main__":
    print(json.dumps(score(json.loads(Path(sys.argv[1]).read_text())),indent=2,allow_nan=False))
