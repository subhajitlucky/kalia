"""Private training-only pilot selection, no optimization or model access."""
from pathlib import Path
import numpy as np, hashlib, random, tiktoken
from collections import Counter,defaultdict
inp=Path('/kaggle/input')
if not inp.is_dir() or list(Path('/dev').glob('nvidia*')) or not __debug__: raise RuntimeError('CPU only')
out=Path('/kaggle/working')
enc=tiktoken.get_encoding('gpt2')
rng=random.Random(5814)
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def checked(name,expected):
    p,=inp.rglob(name)
    assert sha(p)==expected,name
    return p
def data(name,digest):
    p=checked(name,digest)
    return np.memmap(p,mode='r',dtype='<u2')
def read(p):
    with p.open() as f: yield from map(json.loads,f)
def records(a):
    start=0
    for end in np.flatnonzero(a==50256).tolist():
        assert 0<end-start<1024
        yield dict(offset=start,length=end-start)
        start=end+1
    assert start==len(a)
def priority(a):
    seen=set()
    for r in records(a):
        s,n=r['offset'],r['length']
        prefix,body=enc.decode(a[s:s+n].tolist(),errors='strict').split('\nProof\n')
        if len(body.splitlines())<3 or 2*len(enc.encode_ordinary(prefix+'\nProof\n'))>n or body in seen: continue
        seen.add(body)
        yield r
bank={k:data(name,manifest['files']['train.bin']) for k,name,manifest in [
    ('A','books-01-train.bin',BOOKS),('B','math-1024-train.bin',MM),('C','lean-strict/train.bin',LEAN),('D','exact-english/train.bin',EXACT)]}
candidates=defaultdict(list)
for k in 'ABC': candidates[k]=list(priority(bank[k]) if k=='B' else records(bank[k]))
assert len(candidates['B'])==46947
for r in read(checked('exact-english/pilot.jsonl',EXACT['files']['pilot.jsonl'])):
    candidates['D'].append(r)
limits=dict(A=490000,B=150000,C=150000,D=230000,E=160000,F=220000,G=210000,I=24000,R=135000)
for k in limits:
    if k in bank: continue
    name=k+'-train.bin'
    bank[k]=data('mix/'+name,MIX['files'][name])
for r in read(checked('mix/pilot.jsonl',MIX['files']['pilot.jsonl'])):
    if r['source'] in limits and r['source']!='R': candidates[r['source']].append(r)
chosen=[]
import re
old=set()
for j in range(4):
    p,=inp.rglob('R'+str(j)+'.txt')
    old.update(re.findall(r'https://arxiv.org/abs/\S+',p.read_text()))
assert len(old)==40
groups=defaultdict(list)
for r in read(checked('mix/R-train.jsonl',MIX['files']['R-train.jsonl'])):
    m=r['method']
    if m not in ('robotics','mathematics','physics') or r['url'] in old: continue
    t=r['text']
    if re.search(r"(?i:\b(?:medical|clinical|patient\w*|diseases?|treatment|surgery|surgical|opinion|overview|survey|review|tutorial|preliminary|preprint|workshop|project|military|drone\w*|UAV\w*|adversarial|combat|explosive\w*|nuclear|pathogen\w*|missile\w*)\b)|`|\[|\]|[a-z]{3}[A-Z][a-z]{3}|[a-z],[a-z]|[a-z]\.[A-Z][a-z]{3}",t): continue
    if not re.search(r'(?i)\b(?:show|prove|establish|demonstrate|derive|characterize|evaluate|validate|obtain|find|present|introduce)\b',t): continue
    if m=='robotics' and not re.search(r'(?i)experiment|simulat|evaluat|real.world|validat',t): continue
    if not 145<=len(t.split())<=310 or t.count('. ')<4: continue
    groups[m].append(r)
credits={}
preview=[]
for m,n in [('robotics',20),('mathematics',10),('physics',10)]:
    rng.shuffle(groups[m])
    print(m,len(groups[m]),flush=True)
    assert len(groups[m])>=80
    for r in groups[m][:128]:
        candidates['R'].append(r)
        credits[r['sha256']]=dict(url=r['url'],credit=r['credit'])
    preview.extend(groups[m][:n])
limits['R']=sum(r['length'] for r in candidates['R'])
for j in range(4):
    (out/f'S{j}.txt').write_text('\n\n'.join(f"{i+1} {r['method']} {r['url']}\n"+r['text'] for i,r in enumerate(preview) if i//10==j))
tally=Counter()
counts=Counter()
methods=Counter()
seen=set()
for k,limit in limits.items():
    rows=candidates[k]
    rng.shuffle(rows)
    for r in rows:
        s,n=r['offset'],r['length']
        if tally[k]+n>limit: continue
        a=bank[k][s:s+n+1]
        assert 0<n<1024 and len(a)==n+1 and max(a[:-1])<50256 and a[-1]==50256
        t=enc.decode(a[:-1].tolist(),errors='strict')
        h=hashlib.sha256(t.encode()).hexdigest()
        if 'sha256' in r: assert h==r['sha256']
        if 'After 1 derivatives' in t or re.search(r' = (-?[0-9]+/[0-9]+) = \1\.',t): continue
        if h in seen: continue
        seen.add(h)
        m=r.get('method',r.get('family',k))
        chosen.append(dict(source=k,parent_offset=s,length=n,sha256=h,method=m))
        tally[k]+=n
        counts[k]+=1
        methods[k+'/'+m]+=1
    assert tally[k]>.85*limit,(k,tally)
rng.shuffle(chosen)
# Retain the original shuffle and all non-research selections. Only individually
# reviewed abstracts qualify in the pilot. Preserve the full audit sample above.
omit={'2209.05877','2202.03138','2109.09373','2205.06589','2110.10277'}
assert {r['credit']['id'] for r in preview} >= omit
keep={r['sha256'] for r in preview if r['credit']['id'] not in omit}
assert len(keep)==35 and len(chosen)==6552 and sum(tally.values())==1731615
for r in chosen:
    if r['source']=='R' and r['sha256'] not in keep:
        tally['R']-=r['length']
        counts['R']-=1
        methods['R/'+r['method']]-=1
chosen=[r for r in chosen if r['source']!='R' or r['sha256'] in keep]
assert counts['R']==35 and len(chosen)==6203
with (out/'pilot.bin').open('wb') as b,(out/'index.jsonl').open('w') as f:
    for r in chosen:
        s=r['parent_offset']
        r['offset']=b.tell()//2
        if r['source']=='R': r.update(credits[r['sha256']])
        b.write(bank[r['source']][s:s+r['length']+1].tobytes())
        f.write(json.dumps(r)+'\n')
a=np.fromfile(out/'pilot.bin',dtype='<u2')
pos=0
for r in read(out/'index.jsonl'):
    s=r['parent_offset']
    n=r['length']+1
    assert r['offset']==pos and np.array_equal(a[pos:pos+n],bank[r['source']][s:s+n])
    pos+=n
assert pos==len(a)==sum(tally.values())+len(chosen)
summary=dict(tokens=sum(tally.values()),records=len(chosen),tokens_by_source=tally,records_by_source=counts,
             methods=methods,seed=5814,files={p:sha(out/p) for p in ('pilot.bin','index.jsonl')},
             parents={k:sha(Path(v.filename)) for k,v in bank.items()})
(out/'pilot-summary.json').write_text(json.dumps(summary,indent=2))
print(summary,flush=True)
