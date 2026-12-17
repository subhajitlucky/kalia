"""CPU-only exclusion index. Benchmark material never enters training text."""
import json
import zipfile
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import tiktoken
from corpus_gates import window_hashes
from tools.foundation_tasks import probes
from tools.step4_design import questions
from tools.wide_corpus import sha

ROOT = Path("out/step5")
RAW = ROOT / "raw"
DOC = Path("docs/results/x64-stage5")
LOCK = DOC / "inputs.json"


def reference_rows(path):
    if path.suffix == ".zip":
        with zipfile.ZipFile(path) as z:
            for line in z.open("physicaliqa-train-dev/dev.jsonl"):
                row = json.loads(line)
                yield "\n".join(row[k] for k in ("goal", "sol1", "sol2"))
    elif path.suffix == ".bin":
        from tools.foundation_eval import ktok
        tok = ktok()
        source = np.fromfile(path, dtype="<u2")
        if path.name == "academic.bin":
            rows = np.split(source, np.flatnonzero(source == 0)+1)[:-1]
        else:
            rows = source.reshape(256,257)
        for row in rows:
            yield tok.decode(row.tolist(), skip_special_tokens=False)
    elif path.suffix == ".npz":
        enc = tiktoken.get_encoding("gpt2")
        with np.load(path) as archive:
            for name in archive.files:
                for row in archive[name]:
                    yield enc.decode(row.tolist())
    else:
        for batch in pq.ParquetFile(path).iter_batches(256):
            for row in batch.to_pylist():
                fields = []
                for key, value in row.items():
                    if key == "choices":
                        fields.extend(value["text"])
                    elif key == "endings":
                        fields.extend(value)
                    elif isinstance(value, str) and key not in {"id","label","source_id","split","answerKey"}:
                        fields.append(value)
                yield "\n".join(fields)


def index():
    enc = tiktoken.get_encoding("gpt2")
    counts = {}
    def write(rows, dst):
        count = 0
        pending = []
        for text in rows:
            pending.extend(enc.encode_ordinary(text))
            pending.append(enc.eot_token)
            count += 1
            if len(pending) >= 32000:
                window_hashes(np.array(pending,dtype="<u2")).tofile(dst)
                pending.clear()
        window_hashes(np.array(pending,dtype="<u2")).tofile(dst)
        return count
    with (ROOT/"references.bin").open("wb") as dst:
        for item in json.loads(LOCK.read_text())["exclude"]:
            path = Path(item["path"])
            if sha(path) != item["sha256"]:
                raise ValueError(path)
            counts[path.name] = write(reference_rows(path),dst)
        counts["prompts"] = write((r["prompt"] for r in [*probes(),*questions()]),dst)
    h = np.memmap(ROOT/"references.bin", mode="r+", dtype=np.uint64)
    h.sort()
    h.flush()
    print(counts)
    (ROOT/"references.json").write_text(json.dumps(dict(counts=counts,sha256=sha(ROOT/"references.bin"),
        lock=sha(LOCK),script=sha(Path(__file__))),indent=2))


if __name__ == "__main__":
    index()
