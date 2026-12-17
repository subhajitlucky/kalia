from copy import deepcopy
import pytest
from tools.score_wide_pair import decide


def pair():
    scores = dict(edu=[4.]*128,wiki=[3.083]*20)
    a = dict(arm="base",corpus=dict(dev_groups=128,policy="academic-ccby-v1"),seed=1413,
             parent="p",starts=list(range(1024)),gpu="T4",tokens=1048576,
             trace=[[128,100]],initial=scores,final=deepcopy(scores))
    b=deepcopy(a)
    b["arm"]="loop"
    b["final"]["edu"]=[3.99]*128
    return a,b


def test_guards():
    a,b=pair()
    assert decide(a,b)["replicate"]
    b["trace"][-1][1]=180
    assert not decide(a,b)["replicate"]
    b["trace"][-1][1]=140
    b["final"]["wiki"]=[3.12]*20
    assert not decide(a,b)["replicate"]


def test_reject_corruption():
    for key,value in [("starts",[]),("parent","bad"),("seed",2)]:
        a,b=pair()
        b[key]=value
        with pytest.raises(ValueError):
            decide(a,b)
    a,b=pair()
    b["final"]["edu"][0]=float("nan")
    with pytest.raises(ValueError):
        decide(a,b)


def test_single_backbone():
    import json
    from pathlib import Path
    import numpy as np
    from tools.score_wide_pair import decide_single
    root = Path(__file__).resolve().parents[1]/"docs/results/wide-research"
    corpus = json.loads((root/"academic.json").read_text())
    active = json.loads((root/"active.json").read_text())
    _,trial = pair()
    starts = np.random.default_rng(1413).permutation((corpus["tokens"]-1)//1024)[:1024]*1024
    trial.update(parent=active["sha256"],corpus=corpus,trainable=640,base_time=10.,trial_time=15.,
                 starts=starts.tolist(),parameters=active["parameters"]+640)
    assert decide_single(trial)["replicate"]
    trial["trainable"]=150272640
    with pytest.raises(ValueError):
        decide_single(trial)
