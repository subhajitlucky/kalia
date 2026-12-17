"""Offline Kaggle CPU replay of the exact Step 5C sample inside its source modules."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import subprocess
import tarfile
import tempfile

root = Path("/kaggle/input")
if not root.is_dir() or list(Path("/dev").glob("nvidia[0-9]*")):
    raise RuntimeError("Only Kaggle CPU")
os.environ["CUDA_VISIBLE_DEVICES"] = ""
train, = root.rglob("train.jsonl")
preview, = root.rglob("preview.txt")
manifest = json.loads(train.with_name("manifest.json").read_text())


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(data):
    return hashlib.sha256(data).hexdigest()


require(digest(train.read_bytes()) == "1fc658455b82c0c26b2e20e0feb1ddb6761a864d266a5c273a4a31f7ef64c37c", "wrong training set")
rows = list(map(json.loads, random.Random(5302).sample(train.read_text().splitlines(), 40)))
require("\n\n".join(r["name"]+"\n"+r["text"] for r in rows) == preview.read_text(), "sample changed")
require(len({r["name"] for r in rows}) == 40, "repeated names")
print("Matched all 40 excerpts to version 4", flush=True)


def replay(pair):
    i, row = pair
    text = row["text"]
    require(digest(text.encode()) == row["sha256"], "record hash")
    lines = (src/row["file"]).read_text().splitlines()
    start = row["line"] - 1
    if i == 40:
        print(lines[start:start+12], flush=True)
    prefix = lines[start].split(text.splitlines()[0], 1)
    require(len(prefix) == 2, "start mismatch "+row["name"])
    # Preserve attributes, section context and imports. Match the end against
    # the original lines and place a new Lean command immediately after it.
    end = start
    for part in text.splitlines():
        if not part.strip():
            continue
        while end < len(lines) and not lines[end].split("--",1)[0].strip():
            end += 1
        require(part.strip() in lines[end], "line mismatch "+row["name"]+" "+str(end+1))
        end += 1
    label = text.split()[1]
    content = lines[:start] + [prefix[0]+text, "#print axioms "+label] + lines[end:]
    path = work/f"sample{i}.lean"
    path.write_text("\n".join(content)+"\n")
    result = subprocess.run([lean/"bin/lean", "-j1", path], stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, timeout=900)
    log = result.stdout
    ok = result.returncode == 0 and "uses sorry" not in log and "error:" not in log
    print(i, row["name"], ok, log[:300], flush=True)
    return dict(index=i, name=row["name"], file=row["file"], line=start+1, last=end,
                sha256=row["sha256"], passed=ok, output=log[:3000])


with tempfile.TemporaryDirectory() as tmp:
    work = Path(tmp)
    src = work/"lib/src"
    lean = work/"lean-3.33.0-linux"
    for name, (_, expected) in manifest["certificate"]["inputs"].items():
        archive, = root.rglob(name+".bin")
        require(digest(archive.read_bytes()) == expected, name)
        with tarfile.open(archive) as tar:
            for member in tar:
                if not member.isfile():
                    continue
                if name == "lean.tgz":
                    dest = work/member.name
                elif name == "mathlib.tgz":
                    if "/src/" not in member.name or not member.name.endswith(".lean"):
                        continue
                    dest = work/"lib"/member.name.split("/",1)[1]
                else:
                    if not member.name.endswith(".olean"):
                        continue
                    dest = work/"lib"/member.name
                require(dest.resolve().is_relative_to(work), "archive path")
                dest.parent.mkdir(exist_ok=True, parents=True)
                dest.write_bytes(tar.extractfile(member).read())
    (lean/"bin/lean").chmod(0o755)
    os.environ["LEAN_PATH"] = str(lean/"lib/lean/library")+":"+str(src)
    def attempt(pair):
        try:
            return replay(pair)
        except Exception as exc:
            return dict(index=pair[0], name=pair[1]["name"], passed=False, output=str(exc))
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        results = list(pool.map(attempt, [(40, rows[39])] if "--retry40" in sys.argv else enumerate(rows, 1)))
    Path("/kaggle/working/replay.json").write_text(json.dumps(results,indent=2,ensure_ascii=False))
    print("Recompiled", sum(r["passed"] for r in results), "of", len(results), flush=True)
