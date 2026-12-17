from collections import Counter
import pytest
from tools.step5_lean_data import mask, extract, DECL
from tools.step5_lean_pack import deduplicate


def get(text):
    lines = mask(text).split("\n")
    return extract(lines,0,DECL.match(lines[0]))


def test_nested_comments_and_anchors():
    text='/- Intro /- inner -/ note -/\nlemma foo : P := by { apply bar } -- footer'
    assert mask(text).splitlines()[1].strip()=='lemma foo : P := by { apply bar }'
    assert mask('/-- doc --/\nlemma foo').splitlines()[1]=='lemma foo'
    with pytest.raises(ValueError):
        mask('/- unclosed')


def test_extraction_keeps_proof_scope():
    proof="lemma foo : True :=\nbegin\n  exact trivial\nend"
    assert get("@[simp] "+proof+"\nend Outer")==proof
    assert get(proof+"\nadd_decl_doc foo")==proof
    assert get(proof+"\nlemma bar := x")==proof
    assert get(proof.removesuffix("end")) is None


@pytest.mark.parametrize("bad",["sorry","admit","exact_no_check h","{ exact foo","undefined","run_tac x"])
def test_never_accept_unchecked_text(bad):
    assert get("theorem demo : True := by "+bad) is None


def test_dev_precedes_duplicates():
    rows=[dict(split=s,text="lemma "+s+" (a b : G) : a = b → b = a := by { intro h, exact h.symm }")
          for s in ("train","dev")]
    stats=Counter()
    assert list(deduplicate(rows,stats))==rows[1:]
    assert stats["near_copy"]==1


def test_export_dependencies(tmp_path):
    from tools.step5_lean_check import parse_export
    path=tmp_path/"export"
    path.write_text("""1 #NS 0 io_core
2 #NS 0 helper
3 #NS 0 indirect
4 #NS 0 clean
5 #NS 0 classical
6 #NS 5 choice
7 #NS 0 bad_type
0 #ES 0
#AX 1 0
#AX 6 0
1 #EC 1
#DEF 2 0 1
2 #EC 2
3 #EA 0 2
#DEF 3 0 3
4 #EC 6
#DEF 4 0 4
#DEF 7 3 4
""")
    names,info=parse_export(path)
    assert names=={"clean"}
    assert info["excluded_axioms"]==["io_core"]
    assert info["excluded_definitions"]==3
