"""Run as a packaged script in the private Kaggle CPU environment only."""
import random,re,multiprocessing as mp,tiktoken
from collections import Counter, defaultdict
import phase1c_ac,phase1c_de,phase1c_fg,phase1c_bh
mods=dict(A=phase1c_ac,B=phase1c_bh,C=phase1c_ac,D=phase1c_de,E=phase1c_de,F=phase1c_fg,G=phase1c_fg,H=phase1c_bh)
targets=dict(A=100000,B=100000,C=500000,D=200000,E=200000,F=200000,G=200000,H=100000)
out=Path('/kaggle/working')
start=time.monotonic()
def log(*a): print(round(time.monotonic()-start,2),*a,flush=True)
def digest(s): return hashlib.blake2b(s.encode(),digest_size=16).digest()
def norm(s): return ' '.join(s.casefold().split())
def numbers(s): return tuple(map(int,re.findall(r'-?\d+',s)))
def encode(s): return enc.encode_ordinary(s)
def read(p):
    with p.open() as f: yield from map(json.loads,f)
def render(k,seed):
    rng=random.Random(seed)
    item=mods[k].generate(k,rng)
    if not item: return
    method,key,q,steps,y=item
    assert type(key)==tuple and all(isinstance(x,int) for x in key)
    assert all(isinstance(s,str) and s.strip() and '\n' not in s and '<|' not in s for s in [q,y,*steps]),method
    assert len(steps)>=1 or k=='A'
    work='\n'.join(f'{j}. {s}' for j,s in enumerate(steps,1))
    # Keep a direct-answer path so emitting a number does not require generating a derivation.
    style=rng.randrange(4)
    if not steps: style=0
    if style<2:
        text=('Question: ' if style else '')+q+'\nAnswer: '+y+('\nExplanation:\n'+work if work else '')
    elif style==2: text=q+'\n\n'+work+'\nAnswer: '+y
    else: text='Problem: '+q+'\nSolution:\n'+work+'\nResult: '+y
    return method,key,q,y,len(steps),style,text
def partition(k,key):
    group=key[:1] if k=='A' else key
    return 'dev' if digest(str(tuple(sorted(group))))[0]<4 else 'train'
def guard():
    log('loading exclusions')
    M=PRIOR['manifest']
    old=set()
    other=[]
    for r in read(checked('private-questions.jsonl',M['questions'])):
        old.add(numbers(r['prompt']))
    for r in read(checked('private-results.jsonl',PRIOR['predictions'])):
        other.append(grams(np.array(encode(r['prompt']),dtype='<u2')))
        for line in r['prompt'].splitlines():
            if line:
                nums=numbers(line)
                if nums: old.add(nums)
    # Additional in-range copy and arithmetic controls from Phase 1B.
    old.update((a,b) for a in range(10) for b in range(10))
    old.update((x,) for x in range(100))
    for a,b in [(21,10),(12,15),(11,10),(12,11),(80,39),(140,17)]: old.add((a,b))
    old.update([(103,),(142,)])
    for name,h in [('phase1-refs.bin',M['exclusions']),('references.bin',BOOKS['excluded']['sha256'])]:
        other.append(np.fromfile(checked(name,h),dtype='<u8'))
    other.append(index())
    for name,h in [('books-01-dev.bin',BOOKS['files']['dev.bin']),('math-1024-dev.bin',MM['files']['dev.bin']),('lean-strict/dev.bin',LEAN['files']['dev.bin']),('exact-english/dev.bin',EXACT['files']['dev.bin'])]+[('mix/'+k+'-dev.bin',MIX['files'][k+'-dev.bin']) for k in 'EFGRH']:
        a=np.fromfile(checked(name,h),dtype='<u2')
        for j in range(0,len(a),200000): other.append(grams(a[j:j+200012]))
    return old,np.unique(np.concatenate(other))
def make(k):
    goal=targets[k]
    train=Counter()
    dev=Counter()
    seen=set()
    qs=set()
    reject=Counter()
    counts=Counter()
    styles=Counter()
    tokens=Counter()
    written=Counter()
    steps=Counter()
    preview=defaultdict(list)
    rng=random.Random(613000+ord(k))
    meta={s:(out/f'{k}-{s}.jsonl').open('w') for s in ['train','dev']}
    bins={s:(out/f'{k}-{s}.bin').open('wb') for s in meta}
    for i in range(goal*4):
        if counts['train']==goal and counts['dev']==500: break
        seed=ord(k)*10000000+i
        item=render(k,seed)
        if not item:
            reject['degenerate']+=1
            continue
        m,key,q,y,ns,style,text=item
        split=partition(k,key)
        if counts[split]>=(goal if split=='train' else 500):
            reject['split_full']+=1
            continue
        ctr=train if split=='train' else dev
        if ctr[m]>=(goal//4 if split=='train' else 140):
            reject['method_cap']+=1
            continue
        ident=(m,key)
        qh=digest(norm(q))
        if ident in seen or qh in qs:
            reject['duplicate']+=1
            continue
        if key in blocked or numbers(q) in blocked or (k=='A' and key[:1] in blocked) or (k=='C' and key[::-1] in blocked):
            reject['eval_tuple']+=1
            continue
        ids=encode(text)
        if not 6<=len(ids)<1024 or 50256 in ids:
            reject['length']+=1
            continue
        arr=np.asarray(ids,dtype='<u2')
        windows=grams(arr)
        maybe=windows[bitmap[windows & mask]]
        if len(maybe) and np.any(refs[np.searchsorted(refs,maybe).clip(max=len(refs)-1)]==maybe):
            reject['overlap_'+m]+=1
            continue
        seen.add(ident)
        qs.add(qh)
        ctr[m]+=1
        counts[split]+=1
        styles[str(style)]+=1
        steps[split]+=ns
        tokens[split]+=len(ids)
        f=bins[split]
        record=[seed,m,f.tell()//2,len(ids),qh.hex(),hashlib.sha256(text.encode()).hexdigest(),style,ns]
        meta[split].write(json.dumps(record,separators=(',',':'))+'\n')
        f.write(arr.tobytes()+b'\x50\xc4')
        if split=='train':
            if ctr[m]<=48: preview[m].append((seed,text))
            else:
                j=rng.randrange(ctr[m])
                if j<48: preview[m][j]=(seed,text)
        if counts[split]%50000==0: log(k,counts)
    for f in [*meta.values(),*bins.values()]: f.close()
    log(k,'generated',counts,train,reject)
    assert counts['train']>=goal*.80 and counts['dev']==500 and len(train)>=(5 if k in 'FG' else 6) and train.keys()==dev.keys(),k
    # Replay every emitted record and all generator checks, directly against packed content.
    for split in meta:
        p=out/f'{k}-{split}.bin'
        a=np.fromfile(p,dtype='<u2')
        pos=n=0
        for seed,m,offset,length,qh,h,style,ns in read(out/f'{k}-{split}.jsonl'):
            end=pos+length
            assert pos==offset and a[end]==50256
            t=enc.decode(a[pos:end].tolist(),errors='strict')
            method,key,q,ans,num_steps,layout,text=render(k,seed)
            assert (method,num_steps,layout,text)==(m,ns,style,t)
            assert partition(k,key)==split and digest(norm(q)).hex()==qh and hashlib.sha256(t.encode()).hexdigest()==h
            n+=1
            pos=end+1
        assert pos==len(a)==tokens[split]+counts[split] and n==counts[split]
    sample=[]
    for j in range(48):
        for m,items in sorted(preview.items()):
            if j<len(items) and len(sample)<40:
                seed,t=items[j]
                sample.append(f'{len(sample)+1} {m} {seed}\n{t}')
    assert len(sample)==40
    (out/f'review-{k}.txt').write_text('\n\n'.join(sample))
    log(k,'verified',tokens)
    return k,dict(records=counts,tokens=tokens,steps=steps,train=train,dev=dev,styles=styles,reject=reject)
enc=tiktoken.get_encoding('gpt2')
blocked,refs=guard()
mask=np.uint64((1<<29)-1)
bitmap=np.zeros(int(mask)+1,dtype=bool)
bitmap[refs & mask]=True
log('exclusions',len(blocked),len(refs))
for k in mods:
    for j in range(1500): render(k,ord(k)*10000000+j)
log('generator checks passed')
with mp.get_context('fork').Pool(4) as pool:
    stats=dict(pool.imap_unordered(make,'CGDEFAHB'))
log('global deduplication')
unique=set()
for k in sorted(mods):
    for split in ['dev','train']:
        for row in read(out/f'{k}-{split}.jsonl'):
            h=bytes.fromhex(row[4])
            assert h not in unique,k
            unique.add(h)
report=dict(stats=stats,targets=targets,prior_windows=len(refs),excluded_inputs=len(blocked),
            files={p.name:sha(p) for p in out.iterdir() if p.suffix in ['.jsonl','.bin','.txt']})
for s in ['train','dev']:
    report[s]={name:sum(v[name][s] for v in stats.values()) for name in ['tokens','steps','records']}
report['seconds']=time.monotonic()-start
(out/'curriculum.json').write_text(json.dumps(report,indent=2,sort_keys=True))
log('complete',report['train'],report['dev'])
