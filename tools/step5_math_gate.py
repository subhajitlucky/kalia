"""Read-only integrity check for the three linked outputs of the audited math build."""
import json

from tools.step5_math import DOC, ROOT, check, sha


def verify(root=ROOT):
    audit = json.loads((DOC/"audit.json").read_text())
    for key,folder in (("archive","math-01"),("context","math-1024"),("priority","math-priority")):
        evidence = DOC/(key+".json")
        check(sha(evidence)==audit[key],"review changed "+key)
        path = root/folder
        actual = path/("priority.json" if key=="priority" else "manifest.json")
        check(sha(actual)==audit[key],"unreviewed manifest "+key)
        meta = json.loads(evidence.read_text())
        if key=="priority":
            check(meta["parent"]==audit["context"],"wrong index parent")
            files = {"priority.jsonl":meta["sha256"]}
        else:
            files = meta["files"]
            if key=="context":
                check(meta["parent"]==audit["archive"],"wrong context parent")
        for name,h in files.items():
            check(sha(path/name)==h,"artifact changed "+name)


if __name__=="__main__":
    verify()
    print("All audited math files match. No training launched.")
