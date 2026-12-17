from io import StringIO
import pytest
from tools.step5_mm import instructions, apply, Rule, parse
from tools.step5_math import signature, render
from tools.step5_context import view
from tools.step5_math_verify import inspect_text


def test_compression():
    assert list(instructions("( a b ) AZCBUA".split(),()))==["a",None,0,"b",18]
    for code in ("U","?","UZA"):
        with pytest.raises(ValueError):
            list(instructions(["(",")",code],()))


def test_substitution_and_disjoint_variables():
    f = Rule("a","$f",("class","x"))
    g = Rule("b","$f",("class","y"))
    h = Rule("p","$e",("|-","x","=","y"))
    r = Rule("sym","$a",("|-","y","=","x"),(f,g,h),(("x","y"),))
    args = [(("class","A"),None),(("class","B"),None),(("|-","A","=","B"),1)]
    assert apply(r,args,{"A","B"},{("A","B")})==( ("|-","B","=","A"),(1,) )
    with pytest.raises(ValueError,match="distinct"):
        apply(r,args,{"A","B"},set())
    with pytest.raises(ValueError,match="premise"):
        apply(r,args[:2]+[(("|-","B","=","A"),1)],{"A","B"},{("A","B")})
    with pytest.raises(ValueError,match="type"):
        apply(r,[(("wff","A"),None)]+args[1:],{"A","B"},{("A","B")})


def test_replay_rejects_corruption():
    prefix = "$c wff |- $. $v ph $. wph $f wff ph $. ax $a |- ph $. t $p |- ph $= "
    assert len(list(parse(StringIO(prefix+"( ax ) AB $."))))==1
    for bad in ["( ax ) A", "wph t", "wph ax wph", "ax", "( ax ) C"]:
        with pytest.raises(ValueError):
            list(parse(StringIO(prefix+bad+" $.")))


def example():
    return ["test",1,"eqchain",["|-","D"],[["h","$e",["|-","A"]]],[],
            [["a",["h"],["|-","B"]],["b",[1],["|-","C"]],["c",[2],["|-","D"]]],[],[]]


def test_cut_and_independent_check():
    row=example()
    assert inspect_text(row,None,render(row))==3
    cut=view(row,[2,3])
    text=render(cut).replace("Theorem ","Derivation from ",1)
    assert "Given step1  |- B" in text
    assert inspect_text(row,[2,3],text)==2
    for bad in [text.replace("|- B","|- C"),text.replace("b (step1)","b (1)"),
                text.replace("Claim |- D","Claim |- A")]:
        with pytest.raises(ValueError):
            inspect_text(row,[2,3],bad)
    with pytest.raises(ValueError,match="disconnected"):
        view(row,[1,3])


def test_normalized_signature():
    a=example()
    a[4].append(["cD","$f",["class","D"]])
    b=example()
    b[4].append(["cX","$f",["class","X"]])
    b[3]=["|-","X"]
    assert signature(a)[1]==signature(b)[1]
    b[4][-1][-1][0]="wff"
    assert signature(a)[1]!=signature(b)[1]


def test_gate_rejects_new_manifest(tmp_path):
    from tools.step5_math_gate import verify
    d=tmp_path/"math-01"
    d.mkdir()
    (d/"manifest.json").write_text("{}")
    with pytest.raises(ValueError,match="unreviewed manifest"):
        verify(tmp_path)
