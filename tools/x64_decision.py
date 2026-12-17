"""Paired screen on a frozen backbone. Positive advantage is better."""
import numpy as np


def decide(r):
    if r["arm"] not in ("loop","memory") or r["seed"] not in (1415,1416):
        raise ValueError("unknown run")
    if r["trainable"]!={"loop":512,"memory":8421376}[r["arm"]]:
        raise ValueError("wrong trainable count")
    if not 1<=r["steps"]<=256 or r["tokens"]!=1024*r["steps"]:
        raise ValueError("invalid training budget")
    if r["seed"]==1415 and r["steps"]!=128:
        raise ValueError("incomplete screen")
    result={}
    rng=np.random.default_rng(r["seed"])
    for domain,n in (("academic",128),("wiki",32)):
        matrix=np.asarray([r[k][domain] for k in ("off","on")])
        if matrix.shape!=(2,n) or not np.isfinite(matrix).all() or (matrix<=0).any():
            raise ValueError("invalid losses")
        delta=matrix[0]-matrix[1]
        ci=np.quantile(rng.choice(delta,(10000,n)).mean(1),[.025,.975])
        result[domain]=dict(base=float(matrix[0].mean()),trial=float(matrix[1].mean()),
                            advantage=float(delta.mean()),ci=ci.tolist())
    times=np.array([r["off_ms"],r["on_ms"]])
    if times.shape!=(2,5) or not np.isfinite(times).all() or (times<=0).any():
        raise ValueError("invalid benchmark")
    ratio=float(np.median(times[1])/np.median(times[0]))
    a=result["academic"]
    result["time_ratio"]=ratio
    result["passed"]=bool(a["advantage"]>=.005 and a["ci"][0]>0 and
                          result["wiki"]["advantage"]>=-.03 and ratio<=1.70)
    return result
