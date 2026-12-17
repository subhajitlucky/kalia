# Bundled by tools/package_mixed.sh. Execute only in the private Kaggle CPU script.
import stage5e,stage5f,stage5g,stage5i,step5_text
def check(ok,msg):
    if not ok: raise ValueError(msg)
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def digest(s): return hashlib.sha256(s.encode()).hexdigest()
def norm(s): return ' '.join(s.casefold().split())
def rows(p):
    with (gzip.open(p,'rt') if p.suffix=='.gz' else p.open()) as f:
        yield from map(json.loads,f)
def emit(f,r): f.write(json.dumps(r,ensure_ascii=False)+'\n')
def temp(k): return Path(work.name,k+'.jsonl')
out=Path('/kaggle/working/mix')
out.mkdir()
gens=dict(E=stage5e,F=stage5f,G=stage5g,I=stage5i)
held={'E':'suffix_array','F':'sampled_poles','G':'dihedral_orbits'}
def example(k,seed):
    pair=gens[k].generate(random.Random(seed))
    if pair is None: return
    q,steps,m=pair
    check(len(steps)>=3 and all(steps),m)
    text=q+'\n\n'+'\n'.join(f'{i}. {s}' for i,s in enumerate(steps,1))
    return dict(text=text,method=m,seed=seed,steps=len(steps),split='dev' if held.get(k)==m else 'train')
def generate(k):
    count=Counter()
    seen=set()
    with temp(k).open('w') as f:
        for i in range(11000 if k=='I' else 66000):
            r=example(k,ord(k)*100000+i)
            if not r: continue
            m=r['method']
            if count[m]>=(256 if r['split']=='dev' else 4000): continue
            q=norm(r['text'].split('\n\n')[0])
            if q in seen: continue
            seen.add(q)
            count[m]+=1
            emit(f,r)
    print(k,count,flush=True)
    return count
bad=re.compile(r'(?i)https?://|www\.|@|[\\$\{\}�]|<\||\b(?:withdrawn|retracted|erratum|corrigendum|figure|appendix|weapon\w*|military|gun|missile\w*|bomb\w*|warfare|rifle|firearm\w*|attack\w*|malware|exploit\w*|cyber\w*|pathogen\w*|virus\w*|bacteri\w*|GSM8K|MMLU|HumanEval|MathQA|distillation|teacher model|benchmark test set)\b')
def papers():
    p,=inp.rglob('research.jsonl.gz')
    info=json.loads(p.with_name('research.json').read_text())
    docs=list(rows(p))
    check(len(docs)==info['records'],'source')
    random.Random(5703).shuffle(docs)
    dev_auth=set()
    tally=Counter()
    with temp('R').open('w') as f:
        for d in docs:
            title=' '.join(d['title'].split())
            body=' '.join(d['abstract'].split())
            cat=d['categories'].split()[0]
            if not (100<=len(body.split())<=380 and body.endswith('.') and body[:1].isupper() and title and body.count('. ')>=3): continue
            if bad.search(title+' '+body) or len(re.findall(r'\b(the|of|and|is|to|in|a|for|with|we)\b',body.lower()))<13: continue
            if re.search(r'\[\d|\^|_|\.\.\.|[<>]|[A-Z]{10}',body+title) or any(body.count(a)!=body.count(b) for a,b in ['()','[]']): continue
            m='robotics' if cat=='cs.RO' else 'mathematics' if cat.startswith('math.') else 'systems' if cat in ('cs.SY','eess.SY') else 'physics' if cat.startswith(('physics.','quant-ph')) else 'computing'
            authors={norm(' '.join(a[:2])) for a in d['authors_parsed']}
            if not authors or '' in authors or not d['authors']: continue
            split='dev' if tally[m]<24 else 'train'
            if split=='dev': dev_auth.update(authors)
            if tally[m]>=dict(robotics=10000,systems=4000,physics=4500,computing=4500,mathematics=8000)[m]: continue
            tally[m]+=1
            emit(f,dict(text=title+'\n\n'+body,method=m,split=split,credit={a:b for a,b in d.items() if a not in ('title','abstract')},url='https://arxiv.org/abs/'+d['id']))
    print('abstracts',tally,flush=True)
    return info,dev_auth
def manuals(enc):
    import shutil
    sources={}
    with temp('H').open('w') as f:
        for meta in sorted(inp.rglob('metadata.json')):
            repo=meta.parent.name
            if repo!='cpython' and not repo.startswith('osbooks-'): continue
            info=json.loads(meta.read_text())
            path=meta.with_name('docs.jsonl.gz')
            license=meta.with_name('LICENSE.txt')
            if not path.exists() or not license.exists(): continue
            docs=dict(rows(path))
            if repo=='cpython':
                check('PYTHON SOFTWARE FOUNDATION LICENSE' in license.read_text(),'PSF')
                modules={p for p in docs if p.startswith(('Doc/howto/','Doc/tutorial/','Doc/reference/','Doc/library/'))}
            else:
                if not license.read_text().lstrip().startswith('Attribution 4.0 International'): continue
                modules=set()
                for name,s in docs.items():
                    if not name.endswith('.collection.xml'): continue
                    root=step5_text.xml(s.encode())
                    if not any('creativecommons.org/licenses/by/4.0' in x.get('url','') for x in root.iter() if step5_text.tag(x)=='license'): continue
                    if not any(x.text=='en' for x in root.iter() if step5_text.tag(x)=='language'): continue
                    modules.update('modules/'+x.get('document','')+'/index.cnxml' for x in root.iter() if step5_text.tag(x)=='module')
            if not modules: continue
            sources[repo]=info
            shutil.copyfile(license,out/(repo+'-LICENSE.txt'))
            for name in sorted(modules & docs.keys()):
                raw=docs[name]
                if repo=='cpython':
                    parts=[(' '.join(s.split()),'prose') for s in re.split(r'\n\s*\n',raw) if s and s[0].isupper() and not re.search(r'`|\*|::|\|',s)]
                else:
                    try: doc=step5_text.xml(raw.encode())
                    except (step5_text.Reject,step5_text.ET.ParseError): continue
                    if any(x.get("url","").replace("http://","https://")!="https://creativecommons.org/licenses/by/4.0/" for x in doc.findall(".//{*}license")): continue
                    parts=step5_text.passages(doc,enc,Counter())
                for text,kind in parts:
                    if kind!='prose' or bad.search(text) or step5_text.quality(text,enc.encode_ordinary(text)): continue
                    if re.search(r'(?i)\b(?:below|above|previous|next section|following|chapter|exercise|see also|as shown|this book|these examples|these two|the excerpt|your essay|your paper|your instructor|answer the questions|as discussed)\b',text): continue
                    if re.match(r'(?i)^(?:it |this |these |those |they |such |however|but |for example|instead|in addition|again|also|here |another |now |he |she |then |so |in contrast)',text): continue
                    emit(f,dict(text=text,method=repo,split='dev' if int(digest(name),16)%20==0 else 'train',path=name,raw_sha256=digest(raw),url='https://github.com/'+info['repo']+'/blob/'+info['rev']+'/'+name))
    print('manuals',sources,flush=True)
    return sources

print('CPU workers',flush=True)
with mp.get_context('fork').Pool(4) as pool:
    pending=pool.map_async(generate,list(gens))
    research,blocked=papers()
    enc=tiktoken.get_encoding('gpt2')
    sources=manuals(enc)
    counts=pending.get()
print('checking earlier sources',flush=True)
parts=[exclusions()]
for name in ['train.bin','dev.bin']:
    p,=inp.rglob('exact-english/'+name)
    check(sha(p)==EXACT['files'][name],'5D')
    arr=np.fromfile(p,dtype='<u2')
    for i in range(0,len(arr),200000): parts.append(grams(arr[i:i+200012]))
refs=np.unique(np.concatenate(parts))
del parts
report=dict(research=research,sources=sources,prior_windows=len(refs),candidates=dict(zip(gens,counts)),stats={},reject=Counter())
print('indexed',len(refs),flush=True)
seen=set()
shingles=set()
devgrams=[]
keys='EFGIRH'
def accept(k,r):
    if k=='R' and r['split']=='train' and blocked.intersection(norm(' '.join(a[:2])) for a in r['credit']['authors_parsed']): return 'author'
    t=r['text']
    key=digest(norm(t.split('\n\n')[0] if k!='H' else t))
    if key in seen: return 'duplicate'
    ids=enc.encode_ordinary(t)
    if not 85<=len(ids)<=1023 or 50256 in ids: return 'length'
    a=np.asarray(ids,dtype='<u2')
    if hits(a,refs): return 'overlap'
    if k in 'RH':
        w=norm(t).split()
        ss={hash(tuple(w[i:i+8])) for i in range(len(w)-7)}
        if len(ss)<.85*(len(w)-7) or len(ss & shingles)>.15*len(ss): return 'repeated'
        shingles.update(ss)
    seen.add(key)
    return a
for split in ['dev','train']:
    for k in keys:
        base=out/(k+'-'+split)
        tally=Counter()
        with base.with_suffix('.bin').open('wb') as b,base.with_suffix('.jsonl').open('w') as f:
            for r in rows(temp(k)):
                if r['split']!=split: continue
                ids=accept(k,r)
                if isinstance(ids,str):
                    report['reject'][k+'-'+ids]+=1
                    continue
                tally[r['method']]+=1
                r.update(offset=b.tell()//2,length=len(ids),sha256=digest(r['text']))
                emit(f,r)
                b.write(ids.tobytes()+b'\x50\xc4')
                if split=='dev': devgrams.append(grams(ids))
        print(base,tally,flush=True)
        report['stats'][base.name]=dict(methods=tally,records=sum(tally.values()))
    if split=='dev': refs=np.unique(np.concatenate([refs]+devgrams))
rng=random.Random(5789)
pilot=[]
for split in ['dev','train']:
    for k in keys:
        base=out/(k+'-'+split)
        a=np.fromfile(base.with_suffix('.bin'),dtype='<u2')
        pos=steps=0
        tally=Counter()
        sample=defaultdict(list)
        for r in rows(base.with_suffix('.jsonl')):
            end=pos+r['length']
            ids=a[pos:end]
            t=enc.decode(ids.tolist(),errors='strict')
            check(pos==r['offset'] and a[end]==50256 and r['text']==t and digest(t)==r['sha256'] and r['split']==split,'binary')
            m=r['method']
            if k in gens:
                replay=example(k,r['seed'])
                check(all(r[x]==v for x,v in replay.items()),'generator')
                steps+=r['steps']
            if split=='train':
                check(not hits(ids,refs),'train overlap')
                sample[m].append(r)
            pos=end+1
            tally[m]+=1
        stat=report['stats'][base.name]
        check(pos==len(a) and tally==stat['methods'],'count')
        stat.update(tokens=pos-stat['records'],steps=steps)
        if split=='train':
            check(stat['records']>=40,base.name)
            preview=[]
            for m,items in sample.items():
                rng.shuffle(items)
                for r in items[:128]:
                    pilot.append(dict(source=k,**{x:r[x] for x in ('offset','length','sha256','method')}))
            while len(preview)<40:
                for m,items in sorted(sample.items()):
                    if items and len(preview)<40:
                        r=items.pop()
                        preview.append(f"{len(preview)+1} {m} {r.get('seed',r.get('url'))}\n"+r['text'])
            for i in range(0,40,10): (out.parent/(k+str(i//10)+'.txt')).write_text('\n\n'.join(preview[i:i+10]))
        print('replayed',base,stat,flush=True)
rng.shuffle(pilot)
with (out/'pilot.jsonl').open('w') as f:
    for r in pilot: emit(f,r)
report['pilot']=dict(records=len(pilot),tokens=sum(r['length'] for r in pilot))
report['files']={p.name:sha(p) for p in out.iterdir()}
(out.parent/'report.json').write_text(json.dumps(report,indent=2))
print('complete',report['pilot'],report['reject'],flush=True)
