import requests,json,hashlib,re,tarfile,tempfile,random,io
from collections import Counter
from pathlib import Path
import numpy as np
import tiktoken

inp=Path('/kaggle/input')
if not inp.is_dir() or list(Path('/dev').glob('nvidia*')):
    raise RuntimeError('Kaggle CPU only')
def check(ok,msg):
    if not ok:
        raise ValueError(msg)
def digest(b):
    return hashlib.sha256(b).hexdigest()
def sha(p):
    return digest(p.read_bytes())
rev='27abc3a4bf1fb61d403cba8203397d6b64a5801a'
archive=requests.get('https://codeload.github.com/metamath/set.mm/tar.gz/'+rev,timeout=100).content
check(digest(archive)=='e10d8fc85e1d90e9451c7d9f7775f01e5cd6d255904235736016520f298a7504','archive')
with tarfile.open(fileobj=io.BytesIO(archive)) as z:
    data=z.extractfile('set.mm-'+rev+'/set.mm').read()
    license_data=z.extractfile('set.mm-'+rev+'/LICENSE').read()
check(digest(data)=='b61f8212a8f1e14a245e433b615c92d7a75f297d24fb0477e6f023f5158376f8','database')
book=data.decode().splitlines()[:417702]
comments={}
locations={}
for m in re.finditer(r'\$\((.*?)\$\)(\s+)([\w.-]+)\s+\$[pa]\s+\|-', '\n'.join(book),re.S):
    desc=' '.join(m[1].rsplit('$(',1)[-1].split())
    comments[m[3]]=desc
for i,line in enumerate(book,1):
    match=re.match(r'\s*([\w.-]+)\s+\$[pa]\s+',line)
    if match:
        locations[match[1]]=i
print('linked',len(comments),len(locations),flush=True)

# Each inference retains its expression and parent references. Only a glossary
# of unambiguous logical operators and class names changes the display.
from functools import lru_cache
@lru_cache(None)
def reason(name):
    c=comments.get(name,'')
    c=c.split(' (Contributed')[0]
    m=re.search(r'(?<![ .])\.(?= |$)',c)
    if not m:
        return ''
    c=c[:m.end()]
    if len(c)>180 or len(c.split())<2 or re.search(r'(?i)(?:\x60|~|https?:|\[|</|&\w+;|[()]\.$(?<!\)\.)|\b(?:obsolete|deprecated|discouraged|shorten|shorter|legacy|previous|above|following|lemma for|see also|alternate proof|alternative proof|example of|technical lemma|trivial|proof of|version of|revised|contributed|below|corollary of theorem|theorem \d+|e\.g|i\.e)\b)',c):
        return ''
    if c.count('(')!=c.count(')') or c.count('"')%2 or not re.search('[A-Za-z]{3,}',c):
        return ''
    return c

lex={'->':'implies','<->':'if and only if','/\\':'and','\\/':'or','-.':'not',
     'e.':'belongs to','e/':'does not belong to','C_':'is a subclass of',
     '=/=':'≠','<_':'≤','A.':'for every','E.':'there exists','E!':'there exists exactly one',
     'CC':'ℂ','RR':'ℝ','ZZ':'ℤ','NN':'ℕ','QQ':'ℚ','NN0':'ℕ₀',
     'u.':'∪','i^i':'∩','(/)':'∅','=/=':'≠'}
def read(expr):
    check(expr.startswith('|- '),'missing turnstile')
    return ' '.join(lex.get(t,t) for t in expr.split()[1:])

def explain(raw):
    header,proof=raw.split('\nProof\n')
    lines=header.splitlines()
    whole=lines[0].startswith('Theorem ')
    label=lines[0].split()[-1]
    title=reason(label)
    if not title or label not in locations:
        return 'no title'
    steps=proof.splitlines()
    if len(steps)<3:
        return 'too short'
    out=[('Theorem' if whole else 'Intermediate result in the proof of')+' '+label+'. '+title]
    known=set()
    claim=None
    for line in lines[1:]:
        if line.startswith('Given '):
            name,expr=line[6:].split('  ')
            known.add(name)
            out.append('Assume ('+name+') '+read(expr))
        elif line.startswith('Claim '):
            claim=line[6:]
            out.append('Goal: '+read(claim))
        else:
            key,value=line.split(' ',1)
            prefix={'setvar':'Set variables','class':'Class variables','wff':'Propositions','Distinct':'Distinct variable pairs','Local':'Local variables or restrictions'}[key]
            out.append(prefix+': '+value)
    labels=[]
    referenced=set()
    for i,s in enumerate(steps,1):
        rule,expr=s.split('  ')
        m=re.fullmatch(r'(\d+)\. (\S+)(?: \((.+)\))?',rule)
        check(m and int(m[1])==i,'step index')
        why=reason(m[2])
        if not why:
            return 'unusable explanation'
        deps=m[3].split(', ') if m[3] else []
        check(set(deps)<=known,'out of scope')
        referenced.update(deps)
        labels.append(m[2])
        known.add(str(i))
        context='From '+', '.join(deps)+', apply ' if deps else 'Apply '
        out.append(str(i)+'. '+context+m[2]+'. '+why+'\n   '+read(expr))
    check(expr==claim,'wrong goal')
    if not all(str(n) in referenced for n in range(1,len(steps))):
        return 'unused step'
    if len(set(labels))<3:
        return 'repetitive'
    return '\n'.join(out),label,whole,labels

def source_records(split):
    file,=inp.rglob('math-1024-'+split+'.bin')
    check(sha(file)==MM['files'][split+'.bin'],'changed proof data')
    arr=np.fromfile(file,dtype='<u2')
    start=0
    for end in np.flatnonzero(arr==50256):
        yield int(start),enc.decode(arr[start:end].tolist(),errors='strict')
        start=end+1
    check(start==len(arr),'truncated')

enc=tiktoken.get_encoding('gpt2')
refs=exclusions()
dest=Path('/kaggle/working/annotated')
dest.mkdir()
counts={}
rng=random.Random(5420)
seen=set()
pages=set()
for split in ['dev','train']:
    rows=[]
    stats=Counter()
    rejected=Counter()
    for off,raw in source_records(split):
        result=explain(raw)
        if isinstance(result,str):
            rejected[result]+=1
            continue
        text,name,whole,labels=result
        ids=enc.encode_ordinary(text)
        if len(ids)>1023:
            rejected['size']+=1
            continue
        if hits(np.asarray(ids,dtype='<u2'),refs):
            rejected['overlap']+=1
            continue
        body=digest(text.split('\n1. ',1)[1].encode())
        if body in seen:
            rejected['repeat']+=1
            continue
        seen.add(body)
        if split=='dev':
            pages.add(name)
        else:
            check(name not in pages,'page leak')
        stats['whole' if whole else 'part']+=1
        stats['inferences']+=len(labels)
        stats['tokens']+=len(ids)
        rows.append((dict(label=name,source_line=locations[name],source_offset=off,whole=whole,
                          rules=labels,sha256=digest(text.encode()),length=len(ids),text=text),ids))
    rng.shuffle(rows)
    with (dest/(split+'.bin')).open('wb') as b,(dest/(split+'.jsonl')).open('w') as f:
        for r,ids in rows:
            r['offset']=b.tell()//2
            b.write(np.asarray(ids+[50256],dtype='<u2').tobytes())
            f.write(json.dumps(r,ensure_ascii=False)+'\n')
    arr=np.fromfile(dest/(split+'.bin'),dtype='<u2')
    pos=0
    with (dest/(split+'.jsonl')).open() as f:
        byoffset={}
        for r in map(json.loads,f):
            end=pos+r['length']
            check(r['offset']==pos and arr[end]==50256 and enc.decode(arr[pos:end].tolist())==r['text'] and
                  digest(r['text'].encode())==r['sha256'] and r['source_offset'] not in byoffset,'encoding')
            byoffset[r['source_offset']]=r
            pos=end+1
    check(pos==len(arr) and len(byoffset)==len(rows)>0,'packing')
    for off,raw in source_records(split):
        if off in byoffset:
            r=byoffset.pop(off)
            check(explain(raw)==(r['text'],r['label'],r['whole'],r['rules']),'source')
            for rule in r['rules']+[r['label']]:
                check(comments[rule].startswith(reason(rule)) and reason(rule),'rule text')
    check(not byoffset,'missing record')
    counts[split]=dict(stats,records=len(rows),rejected=rejected)
    print(split,counts[split],flush=True)
sample=random.Random(5421).sample(rows,40)
for start in range(0,40,10):
    Path('/kaggle/working/r'+str(start)+'.txt').write_text('\n\n'.join(str(i)+' '+r['text'] for i,(r,_) in enumerate(sample[start:start+10],start+1)))
(dest/'LICENSE').write_bytes(license_data)
(dest/'NOTICE.txt').write_text('Metamath set.mm by Norman Megill and contributors, CC0. https://github.com/metamath/set.mm/tree/'+rev+'. Opening rule descriptions retained. Formulas use controlled English labels for selected tokens. Offsets address the verified Step 5B context split. Alternative view only.')
(dest/'manifest.json').write_text(json.dumps(dict(rev=rev,source=MM['files'],stats=counts,seed=5421,glossary=lex,
  tokenizer='gpt2',dtype='<u2',eos=50256,files={p.name:sha(p) for p in dest.iterdir()}),indent=2))
