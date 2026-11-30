"""Kaggle CPU: build a 1B-token code-tracing shard and code eval set.

Every example is a short Python program whose printed output is an integer.
The chain of thought traces the program. Reuses the v2 tokenizer/writer.

This is a hedge for a post-10B code phase, not part of the 1B pilot.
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
PREFIX = "v5"
TRAIN_TOKENS = 1_000_000_000
VAL_TOKENS = 10_000_000
N_EVAL = 300

INTROS = [
    "Let's trace the code step by step.",
    "We can execute the code in our head.",
    "Let's follow the program line by line.",
    "Trace the variables through the code.",
    "Let's evaluate the code carefully.",
    "We can walk through the execution.",
    "Let's see what the program prints.",
    "Follow the code from top to bottom.",
    "We can simulate the program.",
    "Let's step through the code.",
    "Here is the execution trace.",
    "We can compute the output line by line.",
    "Let's track each variable.",
    "Follow the loop carefully.",
    "We can reason about the output.",
    "Let's run the program mentally.",
    "Here is how the code evaluates.",
    "We can trace the values.",
    "Let's work out the printed value.",
    "Step through the code and track the result.",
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


def list_sum(n4, rng, split):
    nums = [rng.randint(1, 30) for _ in range(rng.randint(3, 6))]
    ans = sum(nums)
    code = f"nums = {nums}\nprint(sum(nums))"
    expr = " + ".join(str(x) for x in nums)
    cot = [f"The list is {nums}.", f"The sum is {expr} = {ans}."]
    return code, cot, ans, "list_sum"


def list_max(n4, rng, split):
    nums = [rng.randint(1, 50) for _ in range(rng.randint(3, 6))]
    ans = max(nums)
    code = f"nums = {nums}\nprint(max(nums))"
    cot = [f"The list is {nums}.", f"The largest value is {ans}."]
    return code, cot, ans, "list_max"


def list_min(n4, rng, split):
    nums = [rng.randint(1, 50) for _ in range(rng.randint(3, 6))]
    ans = min(nums)
    code = f"nums = {nums}\nprint(min(nums))"
    cot = [f"The list is {nums}.", f"The smallest value is {ans}."]
    return code, cot, ans, "list_min"


def list_count_gt(n4, rng, split):
    nums = [rng.randint(1, 30) for _ in range(rng.randint(4, 7))]
    t = rng.randint(5, 20)
    ans = sum(1 for x in nums if x > t)
    code = (f"nums = {nums}\n"
            f"print(sum(1 for x in nums if x > {t}))")
    big = [x for x in nums if x > t]
    cot = [f"The list is {nums}.", f"Numbers greater than {t}: {big}.",
           f"There are {ans} of them."]
    return code, cot, ans, "list_count_gt"


def list_square_sum(n4, rng, split):
    nums = [rng.randint(1, 12) for _ in range(rng.randint(3, 5))]
    ans = sum(x * x for x in nums)
    code = f"nums = {nums}\nprint(sum(x * x for x in nums))"
    parts = " + ".join(f"{x}*{x}" for x in nums)
    cot = [f"The list is {nums}.", f"The squares are {[x*x for x in nums]}.",
           f"{parts} = {ans}."]
    return code, cot, ans, "list_square_sum"


def dict_get(n4, rng, split):
    a, b, c = rng.randint(1, 30), rng.randint(1, 30), rng.randint(1, 30)
    ans = b
    code = (f"d = {{'a': {a}, 'b': {b}, 'c': {c}}}\n"
            "print(d['b'])")
    cot = [f"The dictionary maps 'b' to {b}.", f"The output is {ans}."]
    return code, cot, ans, "dict_get"


def string_count(n4, rng, split):
    word = rng.choice(["banana", "apple", "committee", "bookkeeper",
                       "mississippi", "parallel", "success", "assess"])
    ch = rng.choice(["a", "s", "p", "e"])
    ans = word.count(ch)
    code = f"word = '{word}'\nprint(word.count('{ch}'))"
    cot = [f"The word is '{word}'.", f"The letter '{ch}' appears {ans} times."]
    return code, cot, ans, "string_count"


def string_len(n4, rng, split):
    word = rng.choice(["cat", "dog", "sun", "book", "tree", "fish",
                       "bird", "star", "apple", "light"])
    ans = len(word)
    code = f"word = '{word}'\nprint(len(word))"
    cot = [f"The word is '{word}'.", f"It has {ans} letters."]
    return code, cot, ans, "string_len"


def loop_sum(n4, rng, split):
    n = rng.randint(3, 30)
    ans = n * (n + 1) // 2
    code = ("total = 0\n"
            f"for i in range(1, {n + 1}):\n"
            "    total += i\n"
            "print(total)")
    cot = [f"The loop adds 1 through {n}.", f"The sum is {ans}."]
    return code, cot, ans, "loop_sum"


def loop_even(n4, rng, split):
    n = rng.randint(6, 40)
    ans = sum(i for i in range(n) if i % 2 == 0)
    code = ("total = 0\n"
            f"for i in range({n}):\n"
            "    if i % 2 == 0:\n"
            "        total += i\n"
            "print(total)")
    evens = [i for i in range(n) if i % 2 == 0]
    expr = " + ".join(str(i) for i in evens)
    cot = [f"The loop adds the even numbers below {n}.", f"{expr} = {ans}."]
    return code, cot, ans, "loop_even"


def loop_odd(n4, rng, split):
    n = rng.randint(6, 40)
    ans = sum(i for i in range(n) if i % 2 == 1)
    code = ("total = 0\n"
            f"for i in range({n}):\n"
            "    if i % 2 == 1:\n"
            "        total += i\n"
            "print(total)")
    odds = [i for i in range(n) if i % 2 == 1]
    expr = " + ".join(str(i) for i in odds)
    cot = [f"The loop adds the odd numbers below {n}.", f"{expr} = {ans}."]
    return code, cot, ans, "loop_odd"


def loop_squares(n4, rng, split):
    n = rng.randint(3, 15)
    ans = sum(i * i for i in range(1, n + 1))
    code = ("total = 0\n"
            f"for i in range(1, {n + 1}):\n"
            "    total += i * i\n"
            "print(total)")
    parts = " + ".join(f"{i}*{i}" for i in range(1, n + 1))
    cot = [f"The loop adds the squares 1 through {n}.", f"{parts} = {ans}."]
    return code, cot, ans, "loop_squares"


def func_add(n4, rng, split):
    a, b = rng.randint(2, 50), rng.randint(2, 50)
    ans = a + b
    code = ("def add(a, b):\n"
            "    return a + b\n\n"
            f"print(add({a}, {b}))")
    cot = [f"The function adds its arguments.", f"{a} + {b} = {ans}."]
    return code, cot, ans, "func_add"


def func_factorial(n4, rng, split):
    n = rng.randint(3, 7)
    ans = 1
    for i in range(1, n + 1):
        ans *= i
    code = ("def fact(n):\n"
            "    result = 1\n"
            "    for i in range(1, n + 1):\n"
            "        result *= i\n"
            "    return result\n\n"
            f"print(fact({n}))")
    cot = [f"The function multiplies 1 through {n}.", f"{n}! = {ans}."]
    return code, cot, ans, "func_factorial"


def func_fib(n4, rng, split):
    n = rng.randint(5, 15)
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    ans = a
    code = ("def fib(n):\n"
            "    a, b = 0, 1\n"
            "    for _ in range(n):\n"
            "        a, b = b, a + b\n"
            "    return a\n\n"
            f"print(fib({n}))")
    cot = [f"The function returns the {n}th Fibonacci number.", f"fib({n}) = {ans}."]
    return code, cot, ans, "func_fib"


def while_sum(n4, rng, split):
    n = rng.randint(4, 30)
    ans = n * (n + 1) // 2
    code = (f"n = {n}\n"
            "total = 0\n"
            "while n > 0:\n"
            "    total += n\n"
            "    n -= 1\n"
            "print(total)")
    cot = [f"The loop adds {n} down to 1.", f"The sum is {ans}."]
    return code, cot, ans, "while_sum"


def nested_loop(n4, rng, split):
    a, b = rng.randint(2, 4), rng.randint(2, 4)
    ans = sum(i * j for i in range(a) for j in range(b))
    code = ("total = 0\n"
            f"for i in range({a}):\n"
            f"    for j in range({b}):\n"
            "        total += i * j\n"
            "print(total)")
    cot = [f"The nested loops run i=0..{a - 1} and j=0..{b - 1}.",
           f"The sum of i*j is {ans}."]
    return code, cot, ans, "nested_loop"


def sort_index(n4, rng, split):
    nums = [rng.randint(1, 50) for _ in range(rng.randint(4, 6))]
    k = rng.randint(0, len(nums) - 1)
    ans = sorted(nums)[k]
    code = f"nums = {nums}\nnums.sort()\nprint(nums[{k}])"
    cot = [f"The list is {nums}.", f"After sorting: {sorted(nums)}.",
           f"Index {k} is {ans}."]
    return code, cot, ans, "sort_index"


def reverse_index(n4, rng, split):
    nums = [rng.randint(1, 50) for _ in range(rng.randint(4, 6))]
    ans = nums[-1]
    code = f"nums = {nums}\nnums.reverse()\nprint(nums[0])"
    cot = [f"The list is {nums}.", f"After reversing, the first value is {ans}."]
    return code, cot, ans, "reverse_index"


def mod(n4, rng, split):
    a = rng.randint(10, 100)
    b = rng.randint(2, 9)
    ans = a % b
    code = f"print({a} % {b})"
    cot = [f"{a} divided by {b} leaves a remainder.", f"{a} % {b} = {ans}."]
    return code, cot, ans, "mod"


def power(n4, rng, split):
    a = rng.randint(2, 9)
    b = rng.randint(2, 3)
    ans = a ** b
    code = f"print({a} ** {b})"
    cot = [f"{a} raised to the power {b}.", f"{a} ** {b} = {ans}."]
    return code, cot, ans, "power"


def slice_len(n4, rng, split):
    word = rng.choice(["cat", "dog", "sun", "book", "tree", "fish",
                       "bird", "star", "apple", "light", "cloud", "river"])
    a = rng.randint(0, min(2, len(word) - 2))
    b = rng.randint(a + 2, len(word))
    ans = b - a
    code = f"word = '{word}'\nprint(len(word[{a}:{b}]))"
    cot = [f"The slice is '{word[a:b]}'.", f"It has {ans} letters."]
    return code, cot, ans, "slice_len"


def list_index(n4, rng, split):
    nums = [rng.randint(1, 50) for _ in range(4)]
    k = rng.randint(0, 3)
    ans = nums[k]
    code = f"nums = {nums}\nprint(nums[{k}])"
    cot = [f"The list is {nums}.", f"Index {k} selects {ans}."]
    return code, cot, ans, "list_index"


def sum_positive(n4, rng, split):
    nums = [rng.randint(-20, 20) for _ in range(rng.randint(4, 6))]
    ans = sum(x for x in nums if x > 0)
    code = f"nums = {nums}\nprint(sum(x for x in nums if x > 0))"
    pos = [x for x in nums if x > 0]
    cot = [f"The list is {nums}.", f"The positive numbers are {pos}.",
           f"Their sum is {ans}."]
    return code, cot, ans, "sum_positive"


def count_even(n4, rng, split):
    nums = [rng.randint(1, 50) for _ in range(rng.randint(4, 6))]
    ans = sum(1 for x in nums if x % 2 == 0)
    code = f"nums = {nums}\nprint(sum(1 for x in nums if x % 2 == 0))"
    evens = [x for x in nums if x % 2 == 0]
    cot = [f"The list is {nums}.", f"The even numbers are {evens}.",
           f"There are {ans} of them."]
    return code, cot, ans, "count_even"


FAMILIES = [
    list_sum, list_max, list_min, list_count_gt, list_square_sum,
    dict_get, string_count, string_len, loop_sum, loop_even, loop_odd,
    loop_squares, func_add, func_factorial, func_fib, while_sum,
    nested_loop, sort_index, reverse_index, mod, power, slice_len,
    list_index, sum_positive, count_even,
]


def make_example(n4, rng, split):
    fam = rng.choice(FAMILIES)
    code, cot, ans, label = fam(n4, rng, split)
    intro = rng.choice(INTROS)
    q = "What is the output of this Python code?\n" + code
    text = f"Q: {q}\nA: {intro}\n" + "\n".join(cot) + f"\nThe answer is {ans}.\n"
    return text, q, int(ans), label


def build_file(n4, path: Path, target: int, seed: int, split: str, enc):
    rng = random.Random(seed)

    def tokens():
        while True:
            text, _, _, _ = make_example(n4, rng, split)
            yield n4.encode_text(enc, text)

    return n4.write_tokens(path, tokens(), target)


def build_eval(n4, seed=5027, n=N_EVAL):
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
    n4 = load_v2(find_v2_path())
    try:
        import tiktoken
    except ImportError:
        import subprocess
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "tiktoken"],
                       check=True)
        import tiktoken
    enc = tiktoken.get_encoding("gpt2")

    out = Path("/kaggle/working/n4code")
    out.mkdir(parents=True, exist_ok=True)
    train_path = out / "code_01.bin"
    val_path = out / "code_val.bin"
    print("building code train", TRAIN_TOKENS, flush=True)
    n_train = build_file(n4, train_path, TRAIN_TOKENS, 5026, "train", enc)
    print("building code val", VAL_TOKENS, flush=True)
    n_val = build_file(n4, val_path, VAL_TOKENS, 5027, "eval", enc)
    eval_problems = build_eval(n4)
    (out / "code_eval.json").write_text(json.dumps(eval_problems, indent=2) + "\n")

    rng = random.Random(88)
    samples = [make_example(n4, rng, "train")[0] for _ in range(80)]
    (out / "code_sample.txt").write_text("\n\n".join(samples))

    def sha(path):
        h = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return h.hexdigest()

    manifest = {
        "experiment": "N4-data-v5-code",
        "train_tokens": int(n_train),
        "val_tokens": int(n_val),
        "n_eval_problems": len(eval_problems),
        "families": [f.__name__ for f in FAMILIES],
        "tokenizer": "gpt2",
        "train_sha256": sha(train_path),
        "val_sha256": sha(val_path),
    }
    (out / "code_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2, sort_keys=True), flush=True)

    from huggingface_hub import HfApi
    api = HfApi(token=token)
    for name in ("code_01.bin", "code_val.bin", "code_eval.json",
                 "code_manifest.json", "code_sample.txt"):
        print("uploading", name, flush=True)
        api.upload_file(path_or_fileobj=str(out / name),
                        path_in_repo=f"{PREFIX}/{name}",
                        repo_id=HF_REPO, repo_type="dataset")
    for name in ("code_01.bin", "code_val.bin"):
        (out / name).unlink(missing_ok=True)
    print("uploaded N4 code shard", flush=True)


if __name__ == "__main__":
    main()
