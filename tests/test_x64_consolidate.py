from tools.x64_consolidate import ARMS, SOURCES, blend, select
import pytest


def test_mapping():
    assert all(len(v[2])==64 for v in SOURCES.values())
    assert blend(2,4,6,8,(0,1,1))==8
    assert blend(2,4,6,8,(1,0,0))==4
    assert blend(2,4,6,8,(0,0,0))==2


def test_gates():
    metrics={k:dict(wiki=3.,qa=4.,arithmetic=5.,groups=2) for k in ARMS}
    assert select(metrics)=="base"
    metrics["balanced"]["qa"]=3.5
    assert select(metrics)=="balanced"
    for k,v in [("wiki",3.04),("arithmetic",5.1),("groups",1)]:
        assert select(dict(metrics,balanced={**metrics["balanced"],k:v}))=="base"
    metrics["balanced"]["qa"]=float("nan")
    with pytest.raises(ValueError):
        select(metrics)


def test_report_tampering():
    import json
    from tools.verify_x64_screen import verify
    report=json.loads(json.dumps(dict(sources=SOURCES,arms=ARMS)))
    report.update(changed=["blocks.37.attn.qkv.weight","blocks.37.attn.proj.weight"],
                  winner="base",rows={},results={})
    for k in ARMS:
        report["rows"][k]=dict(qa=[2.]*20,wiki=[3.]*20,arithmetic=[4.]*64,signs=[1]*80)
        report["results"][k]=dict(qa=2,wiki=3,arithmetic=4,signs=80,groups=20)
    assert verify(report)=="base"
    report["rows"]["balanced"]["signs"][0]=0
    with pytest.raises(ValueError):
        verify(report)
