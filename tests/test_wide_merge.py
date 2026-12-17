from tools.wide_merge import select, coefficient


def test_masks():
    for key in ("tok_emb.weight","lm_head.weight","blocks.7.attn.proj.weight"):
        assert coefficient("upper",key)==0
    assert coefficient("upper","blocks.8.attn.proj.weight")==.25
    assert coefficient("quarter","tok_emb.weight")==.25


def test_fallback():
    m = dict(nll=5.,wiki=3.,academic=4.,accuracy=.95)
    scores = dict(base=m,upper=dict(m,nll=4.),quarter=dict(m,nll=3.,academic=4.1))
    assert select(scores)=="upper"
    scores["upper"]["wiki"]=3.04
    assert select(scores)=="base"
