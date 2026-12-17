from collections import Counter
from copy import deepcopy
import numpy as np
import pytest
from tools.foundation_eval import CHECKPOINTS
from tools.foundation_tasks import probes, correct
from tools.score_foundation import validate, compare, DOMAINS, TASKS, summarize


def example():
    return dict(arm="original",sha=CHECKPOINTS["original"][2],device="cpu",torch="test",
                params=147803904,peak_rss_kib=1024,seconds=[1,2,3],wiki_seconds=2,academic_seconds=2,
                texts={d:[dict(key=str(i),bytes=320,tokens=110,bits=640) for i in range(128)]
                       for d in DOMAINS},
                answers=[dict(**r,index=i,raw="",ok=False) for i,r in enumerate(probes())])


def test_strict_scoring():
    assert Counter(p["task"] for p in probes())=={k:32 for k in TASKS}
    assert correct("  Queue.\nA longer sentence","queue|a queue")
    assert not correct("thirteen","three")
    assert not correct("12.5","12")
    assert not correct("The answer is 12.","12")
    assert not correct("","2")


def test_reject_corruption():
    ref=example()
    validate(ref,"original",ref)
    bad=deepcopy(ref)
    bad["texts"]["wiki"][0]["bytes"]+=1
    with pytest.raises(ValueError):
        validate(bad,"original",ref)
    bad=deepcopy(ref)
    bad["answers"][1]["ok"]=True
    with pytest.raises(ValueError):
        validate(bad,"original",ref)


def test_bpb_and_gates():
    ix={k:np.zeros((10,1),dtype=int) for k in (*DOMAINS,*TASKS)}
    p,base=summarize(example(),ix)
    assert p["bpb"]==2 and p["tokens_per_second"]==32
    trial=deepcopy(base)
    assert not compare(trial,base)["qualifies"]
    trial["bpb"]-=.05
    assert compare(trial,base)["qualifies"]
    trial["reading"]-=3/32
    assert not compare(trial,base)["qualifies"]


def test_prefix_diagnostics_do_not_credit_substrings_or_decimals():
    from tools.foundation_format_audit import extra_text
    assert extra_text(dict(raw="12 apples",gold="12"))
    for raw in ("12","12.6","123","a 12"):
        assert not extra_text(dict(raw=raw,gold="12"))
