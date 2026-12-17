import pytest
from tools.score_wide_transfer import summarize
from tools.wide_transfer import examples


def fixture():
    def arm(n, wiki):
        return dict(scores=[[n, 2, n, 2]] * 214, windows=[wiki] * 20)
    return dict(seed=1412, steps=384, train_keys=list(range(6144)),
                pairs=[["qa", i, i+1] for i in range(7000,7428,2)],
                base=arm(2, 3), full=arm(1, 4), half=arm(1, 3.02))


def test_cross():
    assert list(examples([(("A","X"),("B","Y"))])) == [
        ("A","X"), ("A","Y"), ("B","Y"), ("B","X")]


def test_primary_and_retention():
    r = fixture()
    assert summarize(r)["advance"]
    r["half"]["windows"] = [3.04]*20
    assert not summarize(r)["advance"]
    r["half"] = r["base"]
    assert not summarize(r)["advance"]


def test_overlap_and_nan():
    r = fixture()
    r["train_keys"][0] = 7000
    with pytest.raises(ValueError):
        summarize(r)
    r = fixture()
    r["full"]["windows"][0] = float("nan")
    with pytest.raises(ValueError):
        summarize(r)


def test_training_prompts_are_unique_and_test_categories_excluded():
    from tools.wide_transfer import prepare

    class Encoder:
        def encode(self, text):
            return type("Encoded", (), {"ids": list(text.encode())})

    rows = [dict(instruction="Name the planet", response="Earth", category="open_qa"),
            dict(instruction="NAME THE PLANET", response="Mars", category="open_qa"),
            dict(instruction="Write a story", response="Story", category="creative_writing")]
    train, pairs = prepare(rows, Encoder())
    assert len(train) == 1 and train[0][2] == "open_qa"
    assert not pairs
