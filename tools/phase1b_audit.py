"""Score replay, prefix sensitivity and within-group controls, no model access."""
import json,hashlib,re,statistics,math
from collections import defaultdict,Counter
from pathlib import Path
root=Path('/kaggle/input')
assert __debug__ and root.is_dir() and not list(Path('/dev').glob('nvidia*'))
def file(name):
    p,=root.rglob(name)
    return p
def read(name,h):
    p=file(name)
    assert hashlib.sha256(p.read_bytes()).hexdigest()==h
    return list(map(json.loads,p.read_text().splitlines()))
p=file('diagnosis.json')
d=json.loads(p.read_text())
qs=read('private-questions.jsonl','b8b3ce53c30146471372eac88fe4fb014fd919b63c0cd36e65116500844722d3')
rs=read('private-results.jsonl',d['predictions'])
assert len(rs)==4824
arms=defaultdict(dict)
for r in rs:
    i=r['idx']
    assert i not in arms[r['arm']]
    arms[r['arm']][i]=r
def interval(x):
    m=statistics.mean(x)
    w=1.96*statistics.stdev(x)/math.sqrt(len(x))
    return [m,m-w,m+w]
def evaluate(name,arm):
    stats=d['arms'][name]
    assert len(arm)==stats['n']
    c=Counter()
    tokens=Counter()
    integers=Counter()
    grouped=defaultdict(list)
    for i,r in sorted(arm.items()):
        a,b=r['first'],r['next']
        tokens[a]+=1
        if i<2500:
            q=qs[i]
            y=q['answer']
            vals=q['choices']
            scores=dict(zip(vals,r['scores']))
            assert len(scores)==4 and all(math.isfinite(v) for v in scores.values())
            assert max(scores,key=scores.get)==r['choice']
            assert (r['choice']==y)==r['ranked'] and -scores[y]==r['nll']
            c['ranked']+=r['ranked']
            grouped[q['block']].append((i,r,scores))
            if name.startswith('options'):
                displayed=vals[1:]+vals[:1] if name=='options1' else vals
                c['position_'+str(displayed.index(r['choice'])+1)]+=1
        else:
            u,v=divmod(i-3000,10)
            y={'copy':10*u+v,'add':u+v,'multiply':u*v}[name.split('_')[0]]
        if i>=3000:
            c['zero_target']+=int(y==0)
            c['zero_correct']+=int(y==0 and r['correct'])
            c['zero_output']+=int(a==' 0')
        numeric=bool(re.fullmatch(r' [0-9]+',a) and not b[:1].isdigit())
        assert numeric==r['numeric'] and (numeric and a==' '+str(y))==r['correct']
        c['numeric']+=numeric
        c['correct']+=int(numeric and a==' '+str(y))
        if numeric: integers[a]+=1
        if re.match(r'^\s*'+str(y)+r'(?![0-9])',a+b): c['lenient_prefix']+=1
        if not numeric:
            c['whitespace' if not a.strip() else 'word' if a.strip()[0].isalpha() else 'punctuation_or_other']+=1
        if name=='scratch':
            note=r['notes']
            c['has_digit']+=bool(re.search('[0-9]',note))
            c['has_equals']+='=' in note
            c['has_label']+=bool(re.search(r'(?i)answer\s*:',note))
            c['repeats_4gram']+=bool(re.search(r'(?is)(\b\w+(?:\s+\w+){3}\b).*?\1',note))
    for k in ['correct','numeric']+(['ranked'] if grouped else []):
        assert c[k]==stats[k]
    result=dict(counts=c,first=tokens.most_common(4),numbers=integers.most_common(3))
    if grouped:
        margins=[]
        shifts=[]
        for g in grouped.values():
            assert len(g)==4 and len({qs[i]['answer'] for i,_,_ in g})==4
            opts=qs[g[0][0]]['choices']
            assert all(qs[i]['choices']==opts for i,_,_ in g)
            centered={k:statistics.mean(s[k] for _,_,s in g) for k in opts}
            margins.append(statistics.mean(s[qs[i]['answer']]-centered[qs[i]['answer']] for i,_,s in g))
            shifts.append(statistics.mean(int(max(opts,key=lambda k:s[k]-centered[k])==qs[i]['answer']) for i,_,s in g))
        result['within_group_log_gain']=interval(margins)
        result['centered_rank']=interval(shifts)
    return result
result=dict(summary=hashlib.sha256(p.read_bytes()).hexdigest(),arms={k:evaluate(k,v) for k,v in arms.items()})
Path('/kaggle/working/audit-b.json').write_text(json.dumps(result,indent=2))
print('verified',len(rs),flush=True)
