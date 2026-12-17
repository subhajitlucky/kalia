import numpy as np
import pytest
from tools.step5_text import xml, clean, math, Reject
from tools.step5_build import Unique, overlap, window_hashes


def test_math_preserves_structure():
    eq = b"<math><mfrac><mrow><mi>x</mi><mo>-</mo><mn>2</mn></mrow><msup><mi>y</mi><mn>3</mn></msup></mfrac></math>"
    assert math(xml(eq)) == "(x - 2)/(y^{3})"
    assert clean(xml(b"<para>A <term>ratio</term> is "+eq+b".</para>"))=="A ratio is (x - 2)/(y^{3})."


@pytest.mark.parametrize("data", [
    b"<para>Refer to <link/>.</para>", b"<para>Write ____.</para>",
    b"<example><problem>Missing solution.</problem></example>",
    b"<para><math><mfrac><mi>x</mi></mfrac></math></para>",
    b"<para><math><mrow><mystery/></mrow></math></para>",
    b"<!DOCTYPE n><para>untrusted</para>",
])
def test_fail_closed(data):
    with pytest.raises(Reject):
        clean(xml(data))


def test_same_and_near_duplicates():
    seen = Unique()
    words = [f"term{k}" for k in range(90)]
    assert seen.accept(" ".join(words))
    assert not seen.accept(", ".join(words).upper())
    words[::10] = ["variant"]*9
    assert not seen.accept(" ".join(words))
    assert seen.accept(" ".join("new"+w for w in words))


def test_exact_overlap_boundaries():
    refs = np.sort(window_hashes(np.arange(100,dtype=np.uint16)))
    assert overlap([99]+list(range(13)),refs)
    assert overlap(range(87,100),refs)
    assert not overlap(range(12),refs)
    assert not overlap(range(200,240),refs)


def test_ambiguous_units_and_context():
    from tools.step5_text import quality
    with pytest.raises(Reject):
        clean(xml(b"<para><math><msup><mrow><mtext>m/s</mtext></mrow><mn>2</mn></msup></math></para>"))
    for s in ("Figures 1.5 and 1.6","The formula above","industry\x92s"):
        assert quality(s,range(200))=="visual_reference_or_encoding"


def test_step5_source_locks():
    import json
    from tools.step5_build import BOOKS, LOCK
    books = json.loads(BOOKS.read_text())
    assert {b["split"] for b in books}=={"train","dev"}
    assert len(set(b["repo"] for b in books))==len(books)
    assert all(b["license"]=="https://creativecommons.org/licenses/by/4.0/" for b in books)
    assert len(json.loads(LOCK.read_text())["exclude"])==16


def test_verification_rejects_unreviewed_manifest(tmp_path):
    from tools.step5_verify import verify
    (tmp_path/"manifest.json").write_text("{}")
    with pytest.raises(ValueError,match="unreviewed"):
        verify(tmp_path)


def test_review_is_bound_to_exact_files(tmp_path):
    from tools.step5_refs import DOC
    from tools.step5_verify import verify
    import json
    manifest = (DOC/"manifest.json").read_bytes()
    (tmp_path/"manifest.json").write_bytes(manifest)
    first = next(iter(json.loads(manifest)["files"]))
    (tmp_path/first).write_bytes(b"tampered")
    with pytest.raises(ValueError,match="corrupt file"):
        verify(tmp_path)
