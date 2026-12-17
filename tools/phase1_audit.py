"""Read-only score replay and diagnostics on Kaggle CPU, no model."""
from pathlib import Path
from collections import Counter,defaultdict
import json, hashlib, re, statistics, math
root=Path('/kaggle/input')
assert __debug__ and root.exists() and not list(Path('/dev').glob('nvidia*'))
def file(name):
    p,=root.rglob(name)
    return p
report=json.loads(file('phase1.json').read_text())
m=report['manifest']
assert m['questions']=='b8b3ce53c30146471372eac88fe4fb014fd919b63c0cd36e65116500844722d3'
assert m['english']=='13b92d9dd74e09d6865dd9df997a6f3154075d482803b8eab8c576604e6f7ed5'
assert m['exclusions']==hashlib.sha256(file('phase1-refs.bin').read_bytes()).hexdigest()
def read(k,name):
    p=file(name+'.jsonl')
    assert hashlib.sha256(p.read_bytes()).hexdigest()==m[k]
    return list(map(json.loads,p.read_text().splitlines()))
q=read('questions','private-questions')
pred=read('predictions','predictions')
en=read('english','private-english')
ls=read('losses','losses')
assert len(q)==len(pred)==2500 and len(en)==len(ls)==500
assert len(set(r['line'] for r in en))==500
assert [r['line'] for r in en]==[r['line'] for r in ls]
assert abs(statistics.mean(r['nll'] for r in ls)-report['english']['nll'])<1e-10
def verify(tag,v):
    if tag=='balance': return v[0]*v[1]-v[2]
    if tag=='reverse': return (v[1]-v[0])//3
    if tag=='perimeter': return sum(v)*2
    if tag=='remainder': return v[0]%v[1]
    if tag=='average': return sum(v)/3
    if tag=='determinant': return v[0]*v[3]-v[1]*v[2]
    if tag=='inverse': return pow(v[0],-1,v[1])
    if tag=='integral': return v[0]*v[3]**2/2+v[1]*v[3]
    if tag in ('torque','wave'): return math.prod(v)
    if tag=='acceleration': return v[0]+v[1]*v[2]
    if tag=='gear': return v[0]*v[2]/v[1]
    if tag=='search': return sum(i<v[-1] for i in v[:-1])
    if tag=='paths': return min(v[0]+v[2],v[1]+v[3],v[1]+v[4]+v[2])
    if tag=='stack': return v[-2-v[-1]]
    if tag=='ordering': return sum(v)
    if tag=='sets': return v[0]-v[1]-v[2]+v[3]
    if tag=='parity': return sum(i%2==0 for i in range(v[0],v[1]+1))
    if tag=='circuit': return v[2]/(v[0]+v[1])
    if tag=='energy': return v[0]-v[1]
    if tag=='grid': return math.comb(v[2]-v[0]+v[3]-v[1],v[2]-v[0])
    if tag=='clock': return (v[0]+v[-2]*v[-1])%24
    if tag=='batches': return math.ceil(v[1]*v[2]/v[0])
    if tag=='bits': return (v[0]^v[1])+v[2]
    if tag=='residue_pair': return next(i for i in range(v[2]*v[3]) if i%v[2]==v[0] and i%v[3]==v[1])
    raise ValueError(tag)
counts=Counter()
by=defaultdict(Counter)
blocks=defaultdict(list)
def record(d,k): counts[k]+=1; by[d][k]+=1
for i,(row,r) in enumerate(zip(q,pred)):
    d=row['domain']
    assert r['id']==i and all(r[k]==row[k] for k in ['block','domain','method'])
    v=list(map(int,re.findall(r'-?\d+',row['prompt'])))
    y=row['answer']
    assert y==verify(row['method'],v),(row['method'],v,y)
    scores=dict(zip(row['choices'],r['scores']))
    assert len(scores)==4 and y in scores
    best=max(scores,key=scores.get)
    assert best==r['choice'] and r['ranked']==int(best==y) and -scores[y]==r['gold_nll']
    blocks[row['block']].append((best,y))
    record(d,'n')
    if best==y: record(d,'ranked')
    if y in v: record(d,'gold_in_prompt')
    if best in v: record(d,'chosen_in_prompt')
    if v[-1]==y: record(d,'copy_last_correct')
    if v[0]==y: record(d,'copy_first_correct')
    if best==min(scores,key=lambda k:abs(k-v[-1])): record(d,'chose_nearest_last')
    if min(scores,key=lambda k:abs(k-v[-1]))==y: record(d,'nearest_last_correct')
    if r['numeric']:
        z=int(re.match(r' (\d+)',r['prefix'])[1])
        assert not r['greedy'] or z==y
        if r['greedy']: record(d,'greedy')
        elif z in v: record(d,'miss_copies_input_value')
        else: record(d,'miss_other_number')
    else:
        assert not r['greedy']
        record(d,'miss_format')
assert len(blocks)==625 and all(len(v)==len({z[1] for z in v})==4 for v in blocks.values())
for k in ['greedy','ranked','n']: assert counts[k]==report['all'][k]
for d,c in by.items():
    for k in ['greedy','ranked','n']: assert c[k]==report['domains'][d][k]
dist=Counter(sum(a==b for a,b in v) for v in blocks.values())
result=dict(counts=counts,domains=by,groups_by_correct=dist,english_n=500,base_report=hashlib.sha256(file('phase1.json').read_bytes()).hexdigest())
Path('/kaggle/working/audit.json').write_text(json.dumps(result,indent=2))
print(counts,dist,flush=True)
