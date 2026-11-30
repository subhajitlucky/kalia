"""Kaggle CPU: build a 1B-token hard-math/code shard and hard eval set.

Adds harder families to the v2 corpus: three-step arithmetic, percentages,
ratios, averages, unit conversion, geometry, multi-item money, fractions,
two-step algebra, and code tracing. Reuses the v2 generator helpers.

This is P1 material for a post-10B phase, not part of the 1B pilot.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import random
import sys
from pathlib import Path

HF_REPO = "kalia-lm/kalia-n4-data"
PREFIX = "v4"
TRAIN_TOKENS = 1_000_000_000
VAL_TOKENS = 10_000_000
N_EVAL = 400

HARD_INTROS = [
    "Let's solve step by step.",
    "We can solve this step by step.",
    "Let's break it down.",
    "Here is the step-by-step solution.",
    "We can work through this carefully.",
    "Let's work through it one step at a time.",
    "Here is one way to solve it.",
    "We can reason through this.",
    "Let's go through the calculation.",
    "I'll solve it step by step.",
    "Let's compute it carefully.",
    "Here is the calculation.",
    "We can find the answer like this.",
    "Let's take it one step at a time.",
    "The solution is straightforward.",
    "Let's work out the answer.",
    "We can solve it in a few steps.",
    "Here is the reasoning.",
    "Let's calculate it.",
    "We can break the problem into steps.",
]


def find_v2_path() -> Path:
    hits = sorted(Path("/kaggle/input").glob("**/kalia_n4_data_v2_kernel.py"))
    preferred = [p for p in hits if "/kalia-n4-code/" in str(p)]
    assert preferred or hits, f"N4 v2 generator not attached: {hits}"
    return (preferred or hits)[0]


def load_v2(path: Path):
    spec = importlib.util.spec_from_file_location("kalia_n4_v2", path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def three_step(n4, rng, split):
    name, obj = rng.choice(n4.NAMES), rng.choice(n4.OBJECTS)
    a = rng.randint(10, 200)
    b = rng.randint(2, 80)
    c = rng.randint(1, a + b - 1)
    d = rng.randint(2, 80)
    add1 = n4.pick(rng, n4.ADD_VERBS, split)
    sub = n4.pick(rng, n4.SUB_VERBS, split)
    add2 = n4.pick(rng, n4.ADD_VERBS, split)
    ans = a + b - c + d
    q = (f"{name} has {a} {obj}, {add1} {b} more, {sub} {c}, "
         f"then {add2} {d} more. How many {obj} does {name} have now?")
    cot = [
        f"{name} starts with {a} {obj}.",
        f"{name} {add1} {b} more: {a} + {b} = {a + b}.",
        f"{name} {sub} {c}: {a + b} - {c} = {a + b - c}.",
        f"{name} {add2} {d} more: {a + b - c} + {d} = {ans}.",
    ]
    return q, cot, ans, "three_step"


def three_mul(n4, rng, split):
    name, obj = rng.choice(n4.NAMES), rng.choice(n4.OBJECTS)
    plural, singular = rng.choice(n4.CONTAINERS)
    a, b = rng.randint(2, 20), rng.randint(2, 20)
    c = rng.randint(1, 100)
    d = rng.randint(1, a * b + c - 1)
    add = n4.pick(rng, n4.ADD_VERBS, split)
    sub = n4.pick(rng, n4.SUB_VERBS, split)
    ans = a * b + c - d
    q = (f"{name} has {a} {plural} with {b} {obj} in each, {add} {c} more, "
         f"then {sub} {d}. How many {obj} does {name} have left?")
    cot = [
        f"There are {a} {plural} with {b} {obj} each: {a} * {b} = {a * b}.",
        f"{name} {add} {c} more: {a * b} + {c} = {a * b + c}.",
        f"{name} {sub} {d}: {a * b + c} - {d} = {ans}.",
    ]
    return q, cot, ans, "three_mul"


def percent_discount(n4, rng, split):
    price = rng.randint(1, 100) * 20
    p = rng.choice(list(range(5, 100, 5)))
    discount = price * p // 100
    ans = price - discount
    item = rng.choice(["shirt", "book", "toy", "hat", "cup"])
    q = (f"A {item} costs {price} dollars. It is on sale for {p}% off. "
         f"How much does it cost now?")
    cot = [
        f"The discount is {price} * {p} / 100 = {discount} dollars.",
        f"{price} - {discount} = {ans} dollars.",
    ]
    return q, cot, ans, "percent_discount"


def percent_of(n4, rng, split):
    a = rng.randint(1, 50) * 20
    p = rng.choice(list(range(5, 100, 5)))
    ans = a * p // 100
    q = f"What is {p}% of {a}?"
    cot = [
        f"Multiply {a} by {p} and divide by 100.",
        f"{a} * {p} / 100 = {ans}.",
    ]
    return q, cot, ans, "percent_of"


def ratio_share(n4, rng, split):
    a, b = rng.randint(1, 10), rng.randint(1, 10)
    k = rng.randint(2, 30)
    total = (a + b) * k
    ans = a * k
    q = (f"The ratio of boys to girls is {a}:{b}. There are {total} students. "
         f"How many boys are there?")
    cot = [
        f"The total number of ratio parts is {a} + {b} = {a + b}.",
        f"One part is {total} / {a + b} = {k} students.",
        f"Boys are {a} parts: {a} * {k} = {ans}.",
    ]
    return q, cot, ans, "ratio_share"


def average(n4, rng, split):
    n = rng.randint(2, 10)
    avg = rng.randint(2, 200)
    total = n * avg
    q = f"The sum of {n} numbers is {total}. What is their average?"
    cot = [
        f"The average is the sum divided by the count.",
        f"{total} / {n} = {avg}.",
    ]
    return q, cot, avg, "average"


def unit_time(n4, rng, split):
    h = rng.randint(1, 24)
    m = rng.randint(0, 59)
    ans = h * 60 + m
    q = f"How many minutes are in {h} hours and {m} minutes?"
    cot = [
        f"{h} hours is {h} * 60 = {h * 60} minutes.",
        f"{h * 60} + {m} = {ans} minutes.",
    ]
    return q, cot, ans, "unit_time"


def unit_length(n4, rng, split):
    m = rng.randint(1, 100)
    cm = rng.randint(0, 99)
    ans = m * 100 + cm
    q = f"How many centimeters are in {m} meters and {cm} centimeters?"
    cot = [
        f"{m} meters is {m} * 100 = {m * 100} centimeters.",
        f"{m * 100} + {cm} = {ans} centimeters.",
    ]
    return q, cot, ans, "unit_length"


def rectangle_area(n4, rng, split):
    w, h = rng.randint(2, 60), rng.randint(2, 60)
    ans = w * h
    q = (f"A rectangle is {w} cm wide and {h} cm long. "
         f"What is its area in square centimeters?")
    cot = [f"The area of a rectangle is width times length.",
           f"{w} * {h} = {ans}."]
    return q, cot, ans, "rectangle_area"


def rectangle_perimeter(n4, rng, split):
    w, h = rng.randint(2, 60), rng.randint(2, 60)
    ans = 2 * (w + h)
    q = (f"A rectangle is {w} cm wide and {h} cm long. "
         f"What is its perimeter in centimeters?")
    cot = [f"The perimeter is 2 * (width + length).",
           f"2 * ({w} + {h}) = {ans}."]
    return q, cot, ans, "rectangle_perimeter"


def triangle_area(n4, rng, split):
    base = rng.randint(2, 60)
    height = rng.randint(2, 60)
    if (base * height) % 2:
        height += 1
    ans = base * height // 2
    q = (f"A triangle has a base of {base} cm and a height of {height} cm. "
         f"What is its area in square centimeters?")
    cot = [f"The area is base times height divided by 2.",
           f"{base} * {height} / 2 = {ans}."]
    return q, cot, ans, "triangle_area"


def money_multi(n4, rng, split):
    name = rng.choice(n4.NAMES)
    plural, singular = rng.choice(n4.ITEMS)
    a = rng.randint(2, 20)
    b = rng.randint(2, 50)
    cost = a * b
    paid = cost + rng.randint(1, 100)
    ans = paid - cost
    q = (f"{name} buys {a} {plural} at {b} dollars each and pays with "
         f"{paid} dollars. How much change does {name} get?")
    cot = [
        f"The cost is {a} * {b} = {cost} dollars.",
        f"{paid} - {cost} = {ans} dollars.",
    ]
    return q, cot, ans, "money_multi"


def fraction_remaining(n4, rng, split):
    name, obj = rng.choice(n4.NAMES), rng.choice(n4.OBJECTS)
    den = rng.randint(2, 12)
    num = rng.randint(1, den - 1)
    k = rng.randint(2, 20)
    total = den * k
    eaten = num * k
    ans = total - eaten
    q = (f"{name} has {total} {obj}. {name} eats {num}/{den} of them. "
         f"How many {obj} are left?")
    cot = [
        f"One part is {total} / {den} = {k}.",
        f"{name} eats {num} parts: {num} * {k} = {eaten}.",
        f"{total} - {eaten} = {ans}.",
    ]
    return q, cot, ans, "fraction_remaining"


def algebra_parentheses(n4, rng, split):
    a = rng.randint(2, 15)
    b = rng.randint(1, 100)
    ans = rng.randint(2, 100)
    c = a * (ans + b)
    q = f"Solve for x: {a}(x + {b}) = {c}."
    cot = [
        f"Divide both sides by {a}: x + {b} = {c} / {a} = {ans + b}.",
        f"Subtract {b}: x = {ans + b} - {b} = {ans}.",
    ]
    return q, cot, ans, "algebra_parentheses"


def algebra_linear(n4, rng, split):
    a = rng.randint(2, 20)
    ans = rng.randint(2, 100)
    b = rng.randint(1, 200)
    c = a * ans + b
    q = f"Solve for x: {a}x + {b} = {c}."
    cot = [
        f"Subtract {b}: {a}x = {c} - {b} = {c - b}.",
        f"Divide by {a}: x = {c - b} / {a} = {ans}.",
    ]
    return q, cot, ans, "algebra_linear"


def code_loop_even(n4, rng, split):
    n = rng.randint(6, 100)
    ans = sum(i for i in range(n) if i % 2 == 0)
    q = ("What is the output of this Python code?\n"
         "total = 0\n"
         f"for i in range({n}):\n"
         "    if i % 2 == 0:\n"
         "        total += i\n"
         "print(total)")
    evens = [i for i in range(n) if i % 2 == 0]
    expr = " + ".join(str(i) for i in evens)
    cot = [
        f"The loop adds the even numbers below {n}.",
        f"{expr} = {ans}.",
    ]
    return q, cot, ans, "code_loop_even"


def code_list_index(n4, rng, split):
    nums = [rng.randint(1, 100) for _ in range(4)]
    k = rng.randint(0, 3)
    ans = nums[k]
    q = ("What is the output of this Python code?\n"
         f"nums = {nums}\n"
         f"print(nums[{k}])")
    cot = [
        f"The list is {nums}.",
        f"Index {k} selects {ans}.",
    ]
    return q, cot, ans, "code_list_index"


def code_function_square(n4, rng, split):
    n = rng.randint(2, 100)
    ans = n * n + 1
    q = ("What does this Python function return?\n"
         "def f(x):\n"
         "    return x * x + 1\n\n"
         f"print(f({n}))")
    cot = [
        f"Substitute x = {n}: {n} * {n} + 1.",
        f"{n * n} + 1 = {ans}.",
    ]
    return q, cot, ans, "code_function_square"


def code_len_slice(n4, rng, split):
    word = rng.choice(["cat", "dog", "sun", "book", "tree", "fish",
                       "bird", "star", "apple", "light", "cloud", "river",
                       "house", "music", "paper", "green", "happy", "stone",
                       "table", "train"])
    a = rng.randint(0, min(2, len(word) - 2))
    b = rng.randint(a + 2, len(word))
    ans = b - a
    q = ("What is the output of this Python code?\n"
         f"word = '{word}'\n"
         f"print(len(word[{a}:{b}]))")
    cot = [
        f"The slice is '{word[a:b]}'.",
        f"It has {ans} letters.",
    ]
    return q, cot, ans, "code_len_slice"


def two_compare_sum(n4, rng, split):
    name = rng.choice(n4.NAMES)
    other = rng.choice([x for x in n4.NAMES if x != name])
    third = rng.choice([x for x in n4.NAMES if x not in (name, other)])
    obj = rng.choice(n4.OBJECTS)
    b, c = rng.randint(1, 100), rng.randint(1, 100)
    a = b + c + rng.randint(1, 200)
    ans = a - (b + c)
    q = (f"{name} has {a} {obj}, {other} has {b} {obj}, and {third} has "
         f"{c} {obj}. How many more {obj} does {name} have than {other} "
         f"and {third} combined?")
    cot = [
        f"{other} and {third} have {b} + {c} = {b + c} {obj} combined.",
        f"{a} - {b + c} = {ans}.",
    ]
    return q, cot, ans, "two_compare_sum"


MATH_FAMILIES = [
    three_step, three_mul, percent_discount, percent_of, ratio_share,
    average, unit_time, unit_length, rectangle_area, rectangle_perimeter,
    triangle_area, money_multi, fraction_remaining, algebra_parentheses,
    algebra_linear, two_compare_sum,
]

CODE_FAMILIES = [
    code_loop_even, code_list_index, code_function_square, code_len_slice,
]

FAMILIES = MATH_FAMILIES + CODE_FAMILIES
WEIGHTS = [1.0] * len(MATH_FAMILIES) + [0.5] * len(CODE_FAMILIES)


def make_example(n4, rng, split):
    fam = rng.choices(FAMILIES, weights=WEIGHTS, k=1)[0]
    q, cot, ans, label = fam(n4, rng, split)
    intro = rng.choice(HARD_INTROS)
    text = f"Q: {q}\nA: {intro}\n" + "\n".join(cot) + f"\nThe answer is {ans}.\n"
    return text, q, int(ans), label


def build_file(n4, path: Path, target: int, seed: int, split: str, enc):
    rng = random.Random(seed)

    def tokens():
        while True:
            text, _, _, _ = make_example(n4, rng, split)
            yield n4.encode_text(enc, text)

    return n4.write_tokens(path, tokens(), target)


def build_eval(n4, seed=4027, n=N_EVAL):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        text, q, ans, label = make_example(n4, rng, "eval")
        out.append({"q": q, "gold": ans, "family": label, "text": text})
    return out


def main() -> None:
    token = os.environ.get("HF_TOKEN")
    if not token:
        for p in sorted(Path("/kaggle/input").glob("**/token.txt")):
            if "kalia-hf-token" in str(p):
                token = p.read_text().strip()
                break
    assert token, "HF token unavailable"
    os.environ["HF_TOKEN"] = token
    v2_path = find_v2_path()
    print("v2 generator", v2_path, flush=True)
    n4 = load_v2(v2_path)
    try:
        import tiktoken
    except ImportError:
        import subprocess
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tiktoken"],
                       check=True)
        import tiktoken
    enc = tiktoken.get_encoding("gpt2")

    out = Path("/kaggle/working/n4hard")
    out.mkdir(parents=True, exist_ok=True)
    train_path = out / "hard_01.bin"
    val_path = out / "hard_val.bin"
    print("building hard train", TRAIN_TOKENS, flush=True)
    n_train = build_file(n4, train_path, TRAIN_TOKENS, 4026, "train", enc)
    print("building hard val", VAL_TOKENS, flush=True)
    n_val = build_file(n4, val_path, VAL_TOKENS, 4027, "eval", enc)
    eval_problems = build_eval(n4)
    (out / "hard_eval.json").write_text(json.dumps(eval_problems, indent=2) + "\n")

    rng = random.Random(77)
    samples = [make_example(n4, rng, "train")[0] for _ in range(80)]
    (out / "hard_sample.txt").write_text("\n\n".join(samples))

    def sha(path):
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    manifest = {
        "experiment": "N4-data-v4-hard",
        "train_tokens": int(n_train),
        "val_tokens": int(n_val),
        "n_eval_problems": len(eval_problems),
        "families": [f.__name__ for f in FAMILIES],
        "tokenizer": "gpt2",
        "train_sha256": sha(train_path),
        "val_sha256": sha(val_path),
    }
    (out / "hard_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2, sort_keys=True), flush=True)

    from huggingface_hub import HfApi
    api = HfApi(token=token)
    for name in ("hard_01.bin", "hard_val.bin", "hard_eval.json",
                 "hard_manifest.json", "hard_sample.txt"):
        print("uploading", name, flush=True)
        api.upload_file(path_or_fileobj=str(out / name),
                        path_in_repo=f"{PREFIX}/{name}",
                        repo_id=HF_REPO, repo_type="dataset")
    for name in ("hard_01.bin", "hard_val.bin"):
        (out / name).unlink(missing_ok=True)
    print("uploaded N4 hard shard", flush=True)


if __name__ == "__main__":
    main()
