from tools.wide_corpus import quality, classify, shingles
from tools.package_wide_research import package
import json


def test_strict_filters():
    text = " ".join(f"Concept number {i} {chr(97+i)}alpha {chr(97+i)}beta {chr(97+i)}gamma {chr(97+i)}delta illustrates the difference between variable substitution and integration by parts." for i in range(100))
    r = dict(text=text,int_score=5,language_score=.95)
    assert quality(r)
    assert not quality(dict(r,int_score=4))
    assert not quality(dict(r,language_score=.89))
    assert not quality(dict(r,text=text+" Click here"))
    assert classify("https://example.org/a",text)[2] == classify("https://www.example.org/b",text)[2]
    assert classify("https://en.wikipedia.org/wiki/A",text) is None
    assert not shingles(text).isdisjoint(shingles(text.upper()))


def test_private_inputs(tmp_path):
    for arm in ["corpus","loop","memory"]:
        package(arm,tmp_path/arm)
        meta=json.loads((tmp_path/arm/"kernel-metadata.json").read_text())
        assert meta["is_private"] 
        assert meta["enable_gpu"] == (arm!="corpus")
        if arm!="corpus":
            assert meta["kernel_sources"][-1].endswith("academic-v1")


def test_academic():
    from tools.wide_academic import screen,LICENSE
    example = dict(title="Analyzing the complexity of algorithms",authors_parsed=[["Surname"]],
                   license=LICENSE,categories="cs.DS",update_date="2020-03-01",
                   abstract=" ".join(f"The method of approximating the solution is used in example number {i} {chr(97+i)}alpha {chr(97+i)}beta {chr(97+i)}gamma {chr(97+i)}delta." for i in range(12)))
    assert screen(example)
    for key,value in [("license","other"),("update_date","2022-01-01"),
                      ("abstract","Withdrawn. "+example["abstract"]),("categories","other")]:
        assert not screen(dict(example,**{key:value}))
