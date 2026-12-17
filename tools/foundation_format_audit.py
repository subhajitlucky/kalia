"""Exploratory prefix counts only. No changes to the pre-registered strict scores."""
import json
from pathlib import Path
import re
import sys

from tools.foundation_eval import CHECKPOINTS
from tools.foundation_tasks import correct


def extra_text(row):
    if correct(row["raw"], row["gold"]):
        return False
    line=row["raw"].strip().split("\n")[0].casefold()
    return any(re.match(re.escape(s)+r"(?=$|[^\w])(?!(?:[.,]\d))",line)
               for s in row["gold"].casefold().split("|"))


if __name__=="__main__":
    for name in CHECKPOINTS:
        rows=json.loads((Path(sys.argv[1])/(name+".json")).read_text())["answers"]
        prefix=[r["index"] for r in rows if extra_text(r)]
        print(name,"uncredited gold prefixes",len(prefix),prefix)
