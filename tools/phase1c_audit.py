"""Kaggle verification of rendered answers using separate arithmetic rules."""
import re,random,math,multiprocessing as mp
from fractions import Fraction as Q
from collections import Counter
import tiktoken,numpy as np
import phase1c_ac,phase1c_bh,phase1c_de,phase1c_fg
mods=dict(A=phase1c_ac,B=phase1c_bh,C=phase1c_ac,D=phase1c_de,E=phase1c_de,F=phase1c_fg,G=phase1c_fg,H=phase1c_bh)
start=time.monotonic()
enc=tiktoken.get_encoding('gpt2')
out=Path('/kaggle/working')
_checked={}
def checked(name):
    if name in _checked: return _checked[name]
    p,=inp.rglob(name)
    with p.open('rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()==META['files'][name]
    _checked[name]=p
    return p
def digest(s): return hashlib.blake2b(s.encode(),digest_size=16).digest()
def norm(s): return ' '.join(s.casefold().split())
def partition(k,key):
    group=key[:1] if k=='A' else key
    return 'dev' if digest(str(tuple(sorted(group))))[0]<4 else 'train'
def render(k,seed):
    rng=random.Random(seed)
    item=mods[k].generate(k,rng)
    if not item: return
    method,key,q,steps,y=item
    work='\n'.join(f'{j}. {s}' for j,s in enumerate(steps,1))
    style=rng.randrange(4)
    if not steps: style=0
    if style<2:
        text=('Question: ' if style else '')+q+'\nAnswer: '+y+('\nExplanation:\n'+work if work else '')
    elif style==2: text=q+'\n\n'+work+'\nAnswer: '+y
    else: text='Problem: '+q+'\nSolution:\n'+work+'\nResult: '+y
    return method,key,q,y,len(steps),style,text
def read(p):
    with p.open() as f: yield from map(json.loads,f)
def audit_stream(k):
    stats=META['stats'][k]
    result={}
    all_styles=Counter()
    for split in ['dev','train']:
        a=np.fromfile(checked(f'{k}-{split}.bin'),dtype='<u2')
        pos=n=tokens=steps=0
        methods=Counter(); styles=Counter()
        for row in read(checked(f'{k}-{split}.jsonl')):
            seed,m,offset,length,qh,h,style,ns=row
            assert offset==pos and 0<length
            end=pos+length
            assert end<len(a) and a[end]==50256 and not np.any(a[pos:end]==50256)
            got=enc.decode(a[pos:end].tolist(),errors='strict')
            rendered=render(k,seed)
            assert rendered is not None,k
            method,key,q,y,num_steps,layout,text=rendered
            assert (method,num_steps,layout,text)==(m,ns,style,got)
            assert digest(norm(q)).hex()==qh
            assert hashlib.sha256(text.encode()).hexdigest()==h
            assert partition(k,key)==split
            ids=enc.encode_ordinary(text)
            assert len(ids)==length and np.array_equal(a[pos:end],np.asarray(ids,dtype='<u2'))
            assert validate(m,key,q,y) is True,(k,seed,m)
            methods[m]+=1; styles[style]+=1; all_styles[style]+=1
            n+=1; tokens+=length; steps+=ns; pos=end+1
        assert pos==len(a)==tokens+n,k
        assert n==stats['records'][split] and tokens==stats['tokens'][split] and steps==stats['steps'][split],k
        assert dict(methods)==stats[split],k
        result[split]=dict(records=n,tokens=tokens,steps=steps,methods=dict(methods),styles=dict(styles))
    assert dict(all_styles)=={int(a):b for a,b in stats['styles'].items()}
    return k,result
def validate(m,k,q,y):
    if m=='write':return phase1c_ac.parse(y)==k[0]
    if m=='read':
        phrase=q.split('"')[1] if '"' in q else q.removeprefix("Write ").removesuffix(" in digits.")
        return phase1c_ac.parse(phrase.strip())==int(y)
    if m=='repeat':return re.findall(r'\d+',q)==[y]
    if m=='join':return ''.join(re.findall(r'\d',q))==y
    if m=='ungroup':return re.search(r'[0-9]+,[0-9]+',q)[0].replace(',','')==y
    if m=='recover':
        s=next(t for t in re.findall(r'[0-9?]+',q) if '?' in t and len(t)>1)
        return len(y)==1 and s.replace('?',y)==str(k[0])
    if m=='decimal_compare':
        a,p,b,greater=k
        return Q(y)==(max if greater else min)(Q(a,10**p),Q(b,10000))
    if m=='digit_exchange':
        n,i,j=k
        s=list(str(n)[::-1]); s[i],s[j]=s[j],s[i]
        return y==''.join(s[::-1])
    if m=='round_multiple':
        n,u=k
        return int(y)%u==0 and -u<=2*(n-int(y))<u
    if m=='signed_rank':return int(y)==sorted(k[:-1])[k[-1]-1]
    if m=='nearest_value':return int(y)==min(k[1:],key=lambda x:abs(x-k[0]))
    if m=='fraction_compare':
        a,b,c,d=k
        return str(max(Q(a,b),Q(c,d)))==y
    if m=='add':return int(y)-k[0]==k[1]
    if m=='subtract':return int(y)+k[1]==k[0]
    if m=='multiply':return Q(int(y),k[0])==k[1]
    if m=='two_operations':return (int(y)-k[0])==(k[2]-1)*k[1]
    if m=='divide':return int(y)*k[1]==k[0]
    if m=='remainder_div':
        a,b=map(int,y.split(' remainder '))
        return a*k[1]+b==k[0] and 0<b<k[1]
    if m=='fraction_sum':return y==str(Q(*k[:2])+Q(*k[2:]))
    if m=='fraction_quotient':return y==str(Q(*k[:2])/Q(*k[2:]))
    if m=='decimal_difference':return Q(y)==Q(k[0],1000)-Q(k[1],100)
    if m=='decimal_product':return Q(y)==Q(k[0],100)*Q(k[1],10)
    if m=='successive_percent':return Q(y)==k[0]*(1+Q(k[1],100))*(1-Q(k[2],100))
    if m=='reverse_discount':return Q(y)*(1-Q(k[1],100))==Q(k[0],10000)
    if m=='linear_both_sides':return Q(y)==Q(k[3]-k[1],k[0]-k[2])
    if m=='distribute_linear':return Q(y)*(k[0]+k[2])==k[0]*k[1]+k[3]
    if m=='clear_denominators':return (Q(y)+k[0])*k[3]==(Q(y)-k[2])*k[1]
    if m=='system_elimination':
        x,z=map(Q,y.strip('()').split(', '))
        return x+z==k[0] and k[1]*x-k[2]*z==k[3]
    if m=='quadratic_factors':
        u,v=map(int,y.split(', '))
        return u<v and u*v==k[1] and u+v==-k[0]
    if m=='absolute_linear':
        u,v=map(Q,y.split(', '))
        return u<v and k[0]*(v-u)==2*k[2] and k[0]*(v+u)==2*k[1]
    if m=='ticket_mix':
        n,a,b,c=k
        return 0<int(y)<n and (n-int(y))*a+int(y)*b==c
    if m=='rye_fraction':
        a,b,c,n=k
        return (c-a)*n==(b-c)*int(y)
    if m=='cost_intersection':return (k[3]-k[1])*int(y)==k[0]-k[2]
    if m=='two_speeds':
        a,b,n,total=k
        return 0<int(y)<n and a*(n-int(y))+b*int(y)==total
    if m=='row_equation':return int(y)>0 and int(y)*(int(y)+k[0])==k[1]+k[2]
    if m=='tag_colors':
        first=re.search(r'Tag \d+ is (red|blue)',q)[1]
        return (y==first)==(q.count('different colors')%2==0)
    if m=='room_exclusion':
        mapping={int(t):set(map(int,a.split(', '))) for t,a in re.findall(r'(\d+) → \[([\d, ]+)\]',q)}
        target=int(re.search(r'must team (\d+) use',q)[1])
        assigned={}
        while mapping:
            t=next(t for t in mapping if len(mapping[t])==1)
            assigned[t]=mapping.pop(t).pop()
            for a in mapping.values(): a.discard(assigned[t])
        return assigned[target]==int(y) and len(assigned)==4
    if m=='report_consistency':
        c=Counter(k[7:])
        return [x for x in k[:6] if c[x]==k[6]]==[int(y)]
    if m=='prerequisite_closure':
        edges=[tuple(map(int,p)) for p in re.findall(r'\((\d+), (\d+)\)',q)]
        def visit(t):return {v for u,v in edges if u==t}.union(*(visit(v) for u,v in edges if u==t))
        return sorted(visit(k[-1]))==list(map(int,y.split(', ')))
    if m=='cart_order':
        chain={}
        for a,d,b in re.findall(r'(\d+) is (left|right) of (\d+)',q):
            if d=='right':a,b=b,a
            chain[a]=b
        x,=set(chain)-set(chain.values())
        for _ in range(k[-1]-1):x=chain[x]
        return x==y
    if m=='echo_range':return 2000*Q(y)==k[0]*k[1]
    if m=='screw_encoder':return k[1]*Q(y)==k[0]*k[2]
    if m=='lift_efficiency':return Q(y)*k[2]==k[0]*k[1]*Q(49,5)
    if m=='cart_coupling':return Q(y)*(k[0]+k[2])==k[0]*k[1]+k[2]*k[3]
    if m=='stereo_depth':return Q(y)*k[2]==k[0]*k[1]
    if m=='conveyor_timing':return (Q(y)+k[2])*k[0]==1000*k[1]
    raise ValueError(m)
log=lambda *a: print(round(time.monotonic()-start,2),*a,flush=True)
log('verifying',len(META['files']),'file hashes')
for name in META['files']: checked(name)
log('replaying eight streams')
with mp.get_context('fork').Pool(4) as pool:
    streams=dict(pool.map(audit_stream,sorted(mods)))
log('checking global question uniqueness')
seen=set()
for k in sorted(mods):
    for split in ['dev','train']:
        for row in read(checked(f'{k}-{split}.jsonl')):
            h=bytes.fromhex(row[4])
            assert len(h)==16 and h not in seen,k
            seen.add(h)
assert len(seen)==sum(v['records'] for s in streams.values() for v in s.values())
for split in ['train','dev']:
    for field in ['records','tokens','steps']:
        assert sum(s[split][field] for s in streams.values())==META[split][field]
report=dict(status='passed',seconds=time.monotonic()-start,files=len(META['files']),
            streams=streams,total={split:{f:sum(s[split][f] for s in streams.values()) for f in ['records','tokens','steps']} for split in ['dev','train']},
            unique_questions=len(seen),source=META.get('source'),build_seconds=META.get('seconds'),
            prior_windows=META.get('prior_windows'),excluded_inputs=META.get('excluded_inputs'))
(out/'audit.json').write_text(json.dumps(report,indent=2,sort_keys=True))
log('passed',report['total'],'unique',len(seen))
