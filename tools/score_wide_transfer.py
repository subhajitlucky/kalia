"""Analyze saved Kaggle metrics without loading weights."""
import json
from pathlib import Path
import sys

import numpy as np


def summarize(report):
    pairs = report["pairs"]
    keys = [k for _, a, b in pairs for k in (a, b)]
    train = set(report["train_keys"])
    if (len(pairs) != 214 or len(set(keys)) != 428 or train.intersection(keys)
            or len(train) != 6144 or report["steps"] != 384 or report["seed"] != 1412):
        raise ValueError("Unexpected split or training budget")
    categories = np.array([p[0] for p in pairs])
    result = {}
    for arm in ("base", "full", "half"):
        raw = report[arm]
        s = np.array(raw["scores"])
        w = np.array(raw["windows"])
        if (s.shape != (214, 4) or w.shape != (20,)
                or not np.isfinite(s).all() or not np.isfinite(w).all()):
            raise ValueError("Invalid score matrix")
        hit = (s[:, 1::2].sum(1) > s[:, ::2].sum(1)).astype(int)
        if arm == "base":
            baseline = hit
        delta = hit - baseline
        rng = np.random.default_rng(1412)
        ci = np.quantile(rng.choice(delta, (10000, len(delta))).mean(1), [.025, .975])
        result[arm] = dict(correct=int(hit.sum()), accuracy=float(hit.mean()),
                           delta=float(delta.mean()), interval=ci.tolist(),
                           nll=float(s[:, ::2].mean()), wiki=float(w.mean()),
                           categories={c: [int(hit[categories == c].sum()), int((categories == c).sum())]
                                       for c in sorted(set(categories))})
    a, b = result["half"], result["base"]
    result["advance"] = bool(a["delta"] >= .05 and a["interval"][0] > 0 and
                             a["nll"] < b["nll"] and a["wiki"] <= b["wiki"] + .03)
    return result


if __name__ == "__main__":
    print(json.dumps(summarize(json.loads(Path(sys.argv[1]).read_text())), indent=2))
