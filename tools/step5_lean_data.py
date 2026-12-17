"""Select named source excerpts linked to rechecked Lean theorem declarations."""
import json
import re
import tarfile
from collections import Counter
from tools.step5_lean_check import BASE, SKIP, inventory, INPUTS
from tools.step5_math import check, digest, sha, tiktoken

DECL = re.compile(r"^(?:@\[[^\n]*?\]\s*)?(?:protected )?((?:lemma|theorem)\s+)([\w₀-₉'.]+)(?=\s|:)")
NEXT = re.compile(r"^(?:@\[|#|(?:local |noncomputable |protected |private |meta )*(?:lemma|theorem|end|example|add_decl_doc|variables?|parameters?|section|namespace|noncomputable|universes?|include|omit|class|def|inductive|abbreviation|structure|instance|attribute|open|open_locale|notation|infix[lr]?|prefix|postfix|set_option|run_cmd|initialize|export|mutual|axiom|constant|alias)\b)")
BLOCKED = re.compile(r'\b(?:sorry|admit|admitted|axiom|unsafe|undefined|run_cmd|run_tac|native_decide|todo|cheat|admit_goal|exact_no_check)\b|"|\x60|�|https?://')
IMPORT = re.compile(r"^import\s+([^\n]+)",re.M)


def mask(text):
    """Hide nested comments without changing declaration lines."""
    tokens = re.compile(r'/-|-/|--|"(?:[^"\\]|\\.)*"')
    result=[]
    depth=0
    pos=0
    while True:
        match=tokens.search(text,pos)
        if match is None:
            break
        item=match[0]
        if not depth:
            result.append(text[pos:match.start()])
        if item=="/-":
            if depth==0:
                start=match.start()
            depth+=1
        elif depth and item=="-/":
            depth-=1
            if depth==0:
                result.append(re.sub(r"[^\n]"," ",text[start:match.end()]))
        elif not depth and item=="--":
            pos=text.find("\n",match.end())
            if pos<0:
                return "".join(result)
            continue
        elif not depth:
            result.append(item)
        elif item.startswith('"') or item=="--":
            pos=match.start()+1
            continue
        pos=match.end()
    check(depth==0,"malformed comment")
    return "".join(result)+text[pos:]


def extract(lines,i,m):
    chunk=[]
    depth=0
    for j in range(i,min(i+160,len(lines))):
        line=lines[j].rstrip()
        if j==i:
            line=line[m.start(1):]
        elif NEXT.match(line) and not (depth>0 and re.match(r"^end\b",line)):
            break
        depth+=len(re.findall(r"\bbegin\b",line))-len(re.findall(r"\bend\b",line))
        chunk.append(line)
    else:
        if i+160<len(lines):
            return None
    text=re.sub(r"\n{3,}", "\n\n", "\n".join(chunk).strip())
    if re.search(r" {32,}",text):
        return None
    if depth or BLOCKED.search(text) or ":=" not in text:
        return None
    if text.endswith((",",":=","...","=>",";")) or "\n|" in text:
        return None
    for a,b in ["()","{}","[]","⟨⟩","⦃⦄"]:
        if text.count(a)!=text.count(b):
            return None
    return text


def sources():
    check(sha(BASE/"mathlib.tgz")==INPUTS["mathlib.tgz"][1],"source")
    with tarfile.open(BASE/"mathlib.tgz") as t:
        for m in t:
            if m.isfile() and "/src/" in m.name and m.name.endswith(".lean"):
                key=m.name.split("/",1)[1]
                if key.startswith("src/"):
                    yield key[4:],t.extractfile(m).read().decode()


def modules():
    held=set()
    imports={}
    for key,raw in sources():
        mod=key[:-5].replace("/",".")
        try:
            text=mask(raw)
        except ValueError:
            raise ValueError("cannot parse "+key)
        imports[mod]={p for group in IMPORT.findall(text) for p in group.split()}
        if mod.startswith("combinatorics.simple_graph."):
            held.add(mod)
    while True:
        new={m for m,deps in imports.items() if deps & held}-held
        if not new:
            break
        held.update(new)
    return held


def candidates(index,names,enc,rejections):
    blocked=modules()
    for key,raw in sources():
        topic=key.split("/")[0]
        if topic in SKIP:
            continue
        split="dev" if key.startswith("combinatorics/simple_graph/") else "train"
        if split=="train" and key[:-5].replace("/",".") in blocked:
            rejections["dependent_or_unparsed_files"]+=1
            continue
        header=raw.split("-/",1)[0]
        if not ("Apache 2.0" in header and "Copyright" in header and "Authors:" in header):
            rejections["unattributed_files"]+=1
            continue
        authors=" ".join(header.split("Authors:",1)[1].split())
        if not authors or len(header)>2000:
            continue
        lines=mask(raw).split("\n")
        for i,line in enumerate(lines):
            m=DECL.match(line)
            if not m:
                continue
            label=m[2]
            matches=[n for n in index.get((key,i+1,m.start(2)),())
                     if (n==label or n.endswith("."+label)) and n in names]
            if len(matches)!=1:
                rejections["no_unique_kernel_anchor"]+=1
                continue
            text=extract(lines,i,m)
            if not text:
                rejections["syntax_or_exclusion"]+=1
                continue
            ids=enc.encode_ordinary(text)
            if not 90<=len(ids)<=1023 or len(text.split(":=",1)[-1].split())<10:
                rejections["short_or_long"]+=1
                continue
            check(enc.decode(ids)==text and enc.eot_token not in ids,"token corruption")
            yield split,dict(file=key,line=i+1,name=matches[0],authors=authors,
                             header=header[2:].strip(),text=text,sha256=digest(text),topic=topic)


def run():
    enc=tiktoken.get_encoding("gpt2")
    rejects=Counter()
    names=set(json.loads((BASE/"names.json").read_text()))
    with (BASE/"candidates.jsonl").open("w") as f:
        for split,row in candidates(inventory(),names,enc,rejects):
            f.write(json.dumps(dict(split=split,**row),ensure_ascii=False)+"\n")
    (BASE/"rejections.json").write_text(json.dumps(rejects))
    print(rejects)


if __name__=="__main__":
    run()
