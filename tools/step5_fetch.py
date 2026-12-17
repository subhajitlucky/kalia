"""Fetch public pinned CPU build inputs. Never download or run remote Python."""
import json
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

from tools.step5_refs import RAW, LOCK, DOC, sha


def fetch(path, url, digest):
    if path.exists():
        if sha(path) != digest:
            raise ValueError(f"Existing input hash mismatch at {path}")
        return
    if not url:
        raise FileNotFoundError(f"Restore private Step 4 input {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        tmp = Path(folder)/"source"
        with urlopen(url, timeout=120) as src, tmp.open("wb") as out:
            shutil.copyfileobj(src, out)
        if sha(tmp) != digest:
            raise ValueError(f"Download hash mismatch for {path}")
        tmp.rename(path)


if __name__ == "__main__":
    for row in json.loads(LOCK.read_text())["exclude"]:
        fetch(Path(row["path"]), row["url"], row["sha256"])
    for row in json.loads((DOC/"books.json").read_text()):
        fetch(RAW/(row["repo"]+".tgz"), row["url"], row["sha256"])
