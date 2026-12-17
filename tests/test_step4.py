from tools.step4_design import order,SEEDS,parse,questions
from collections import Counter


def test_design():
    sets=[]
    for seed in SEEDS:
        combined=set()
        for mix,n in (("manual",3),("research",1),("control",2)):
            batches=order(seed,mix)
            assert len(batches)==32
            assert all(Counter(k for k,j in b)["manual"]==n for b in batches)
            ids={r for b in batches for r in b}
            assert len(ids)==128 and all(0<=j<384 for k,j in ids)
            if mix=="control":
                assert combined.isdisjoint(ids)
            combined.update(ids)
        sets.append(combined)
    assert sets[0].isdisjoint(sets[1])


def test_grader():
    assert parse("Work it out.\nFinal answer: 39.")=="39"
    assert parse("The answer is 15.5") is None
    assert parse("I see 15 beads") is None
    assert parse(" 37.\nNext")=="37"
    assert len({r["prompt"] for r in questions()})==32


def test_paired_bootstrap_and_grader():
    import numpy as np
    import pytest
    from tools.score_step4 import paired, answers
    assert paired(np.array([np.ones((3,32)),np.zeros((3,32))]))==[.5,.5]
    rows=[dict(**q,raw="Final answer: "+q["gold"],answer=q["gold"]) for q in questions()]
    assert answers(rows)["roles"]["correct"]==16
    rows[3]["answer"]="bogus"
    with pytest.raises(ValueError):
        answers(rows)


def test_independent_gold():
    # Reconstruct answers via the inventory equation, independently of prompt generation.
    import re
    for r in questions():
        if r["task"]=="roles":
            n,delta=map(int,re.findall(r"\d+",r["prompt"]))
            if "fewer" in r["prompt"]:
                delta=-delta
            assert int(r["gold"])==n+(delta if ". Tess owns" in r["prompt"] else -delta)


def test_confirmation_requires_both_wiki_samples():
    from tools.score_step4 import score, CHECKPOINTS, DIGEST, CONFIRM, RATES
    import pytest
    cal={k:[3.]*32 for k in ("manual","research")}
    base=dict(cal=cal,final=dict(cal,wiki=[4.]*32,prior=[4.]*32))
    report=dict(device="fixture",base=base,source=CHECKPOINTS["original"][2],data=DIGEST,restored=True,
                confirmation=CONFIRM,rates=RATES,runs={})
    better={k:[2.9]*32 for k in cal}
    for seed in SEEDS:
        for j,mode in enumerate(RATES):
            report["runs"][f"{seed}-research-{mode}"]=dict(
                trainable=147803904,trace=[dict(step=i,seconds=i*(j+1),cal=better) for i in (8,16,24,32)],
                final=dict(better,wiki=[4.]*32,prior=[4.]*32),
                answers=[dict(**q,raw="",answer=None) for q in questions()])
    assert score(report)["provisional"]=="research-adam"
    report["runs"]["4112-research-adam"]["final"]["prior"]=[4.04]*32
    report["runs"]["4111-research-medium"]["final"]["wiki"]=[4.04]*32
    assert score(report)["provisional"]=="research-small"
    report["runs"]["4112-research-small"]["final"]["wiki"]=[float("nan")]*32
    with pytest.raises(ValueError):
        score(report)
