import json
import pytest
from tools.x64_decision import decide
from tools.package_x64_stage3 import package


def fixture():
    return dict(arm="loop",seed=1415,trainable=512,steps=128,tokens=131072,
                off=dict(academic=[4.]*128,wiki=[3.]*32),on=dict(academic=[3.98]*128,wiki=[3.]*32),
                off_ms=[10.]*5,on_ms=[15.]*5)


def test_gate():
    r=fixture()
    assert decide(r)["passed"]
    r["on"]["academic"]=[4.]*128
    assert not decide(r)["passed"]
    r=fixture()
    r["on"]["wiki"]=[3.031]*32
    assert not decide(r)["passed"]
    r=fixture()
    r["on_ms"]=[18.]*5
    assert not decide(r)["passed"]


def test_budget_and_data():
    r=fixture()
    r.update(arm="memory",trainable=8421376,seed=1416,tokens=32768,steps=32)
    assert decide(r)["passed"]
    r["on"]["academic"][2]=float("nan")
    with pytest.raises(ValueError):
        decide(r)


def test_bundle(tmp_path):
    package(tmp_path/"bundle")
    m=json.loads((tmp_path/"bundle/kernel-metadata.json").read_text())
    assert m["is_private"] and m["enable_gpu"] and not m["dataset_sources"]
    assert len(m["kernel_sources"])==2 and "subhajitlucky/kalia-x64-v150-full5" in m["kernel_sources"]


def test_reject_wrong_file(tmp_path):
    import hashlib
    from tools.load_x64_retrofit import check_file
    p=tmp_path/"data"
    p.write_bytes(b"test")
    check_file(p,hashlib.sha256(b"test").hexdigest())
    with pytest.raises(ValueError):
        check_file(p,"1"*64)
