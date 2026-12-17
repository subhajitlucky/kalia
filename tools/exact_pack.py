train='definite_integral exponential_integral taylor polynomial_division interpolation linear_system projection matrix_power recurrence congruence crt modular_power sampling bayes variance series markov constrained_minimum rank_one linear_ode conditional_moment complex_series'.split()
dev=['least_squares','residue']
enc=tiktoken.get_encoding('gpt2')
out=Path('/kaggle/working/exact-english')
out.mkdir()
seen=set()
def format_example(pair):
    task,steps=pair
    check(len(steps)>=3)
    return task+'\n\n'+'\n'.join(f'{i}. {s}' for i,s in enumerate(steps,1))
def sample_line(r):
    return f"{r['family']} {r['seed']}\n"+r['text']
def write(split,kinds,n,refs):
    stats={}
    batch=[]
    for k in kinds:
        attempts=0
        records=0
        rng=random.Random(5450+train.index(k) if k in train else 5480+dev.index(k))
        while records<n:
            attempts+=1
            check(attempts<100*n,k+' exhausted')
            seed=rng.getrandbits(63)
            pair=make(k,random.Random(seed))
            if pair is None: continue
            key=digest(pair[0])
            if key in seen: continue
            text=format_example(pair)
            ids=np.asarray(enc.encode_ordinary(text),dtype='<u2')
            check(len(ids)<1024 and enc.decode(ids.tolist())==text,'encoding')
            if hits(ids,refs):
                if attempts>=200 and records==0:
                    raise ValueError('systematic match '+k)
                continue
            seen.add(key)
            batch.append((dict(family=k,seed=seed,text=text,length=len(ids),steps=len(pair[1]),sha256=digest(text)),ids))
            records+=1
        print(split,k,records,attempts,flush=True)
        stats[k]=dict(records=records,attempts=attempts)
    random.Random(5470).shuffle(batch)
    with (out/(split+'.bin')).open('wb') as b,(out/(split+'.jsonl')).open('w') as f:
        for r,ids in batch:
            r['offset']=b.tell()//2
            f.write(json.dumps(r,ensure_ascii=False)+'\n')
            b.write(ids.tobytes())
            b.write((50256).to_bytes(2,'little'))
    return stats

def verify(split,stats,refs):
    data=np.fromfile(out/(split+'.bin'),dtype='<u2')
    pos=0
    steps=0
    tally=Counter()
    preview=[]
    ranges=[]
    with (out/(split+'.jsonl')).open() as f:
        for n,r in enumerate(map(json.loads,f),1):
            end=pos+r['length']
            ids=data[pos:end]
            k=r['family']
            text=enc.decode(ids.tolist(),errors='strict')
            check(r['offset']==pos and data[end]==50256 and r['text']==text and
                  r['sha256']==digest(text) and text==format_example(make(k,random.Random(r['seed']))),'replay')
            check(not hits(ids,refs),'prior match')
            pos=end+1
            steps+=r['steps']
            tally[k]+=1
            if split=='train':
                if tally[k]<=128:
                    ranges.append({key:r[key] for key in ('family','offset','length','sha256')})
                if tally[k]<=2:
                    preview.append(sample_line(r))
            stats[k]['tokens']=stats[k].get('tokens',0)+len(ids)
    check(pos==len(data) and tally==Counter({k:v['records'] for k,v in stats.items()}),'summary')
    if split=='train':
        with (out/'pilot.jsonl').open('w') as f:
            for r in ranges:
                f.write(json.dumps(r)+'\n')
        for i in range(0,len(preview),10):
            (out.parent/f'check{i}.txt').write_text('\n\n'.join(preview[i:i+10]))
        print('pilot',len(ranges),sum(r['length'] for r in ranges),flush=True)
    return dict(records=n,tokens=pos-n,steps=steps,families=stats)

print('loading exclusions',flush=True)
refs=exclusions()
report={}
for split,kinds,n in [('dev',dev,400),('train',train,8000)]:
    stats=write(split,kinds,n,refs)
    report[split]=verify(split,stats,refs)
    if split=='dev':
        ids=np.fromfile(out/'dev.bin',dtype='<u2')
        refs=np.unique(np.concatenate([refs,grams(ids)]))
    print(split,report[split],flush=True)
(out/'README.txt').write_text('Kalia procedural worked mathematics. Generated from exact arithmetic with fixed English templates and no teacher model. Separate development methods. GPT-2 little-endian uint16 records with one EOS. Use pilot.jsonl offsets into train.bin for a balanced subset, never in addition to the same records. Numeric variants of a family share a solution pattern. Not a test of language transfer. No instruction tuning.\n')
(out/'exact.json').write_text(json.dumps(dict(stats=report,source=sha(Path(__file__)),dtype='<u2',eos=50256,tokenizer='gpt2',
  files={p.name:sha(p) for p in out.iterdir()}),indent=2))
