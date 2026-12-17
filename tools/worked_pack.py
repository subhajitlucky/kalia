def verify(split,refs):
    data=np.fromfile(out/(split+'.bin'),dtype='<u2')
    pos=0
    names=set()
    count=0
    pages={t['id']:t for t in db['dataset']['theorems']}
    with (out/(split+'.jsonl')).open() as f:
        for n,r in enumerate(map(json.loads,f),1):
            end=pos+r['length']
            t=pages[r['id']]
            check(t['id'] not in names and t['id'] in (train if split=='train' else dev),'page leak')
            names.add(t['id'])
            lines=t['proofs'][r['proof']]['contents']
            stop=next(i for i,s in enumerate(lines) if s.strip().lower()=='{{qed}}')
            original='Theorem\n'+wiki(t['contents'])[0]+'\n\nProof\n'+wiki(lines[:stop])[0]
            check(original==r['text']==enc.decode(data[pos:end].tolist(),errors='strict') and
                  enc.encode_ordinary(original)==data[pos:end].tolist() and pos==r['offset'] and
                  data[end]==50256 and end-pos<=1023 and not hits(data[pos:end],refs),'corruption')
            pos=end+1
            count+=r['formula_count']
    check(pos==len(data),'tail')
    return dict(tokens=pos-n,records=n,math_spans=count),names

with tempfile.TemporaryDirectory() as tmp:
    rows=list(render(Path(tmp)))
print('rendered',len(rows),reject,flush=True)
refs=exclusions()
selected=list(select(rows,refs))
stats={}
for split in ['dev','train']:
    pack(split,[(r,ids) for r,ids in selected if r['split']==split])
    stats[split],users=verify(split,refs)
    if split=='dev':
        held_names=users
        refs=np.unique(np.concatenate([refs]+[grams(ids) for r,ids in selected if r['split']=='dev']))
    else:
        check(not held_names & users,'shared page')
    print(split,stats[split],flush=True)
sample=random.Random(5412).sample((out/'train.jsonl').read_text().splitlines(),40)
for i in range(0,40,10):
    (out.parent/("review"+str(i)+".txt")).write_text("\n\n".join(str(j)+" "+str(r["id"])+"\n"+r["text"] for j,r in enumerate(map(json.loads,sample[i:i+10]),i+1)))
(out/'NOTICE.txt').write_text('ProofWiki contributors. CC BY-SA 3.0 https://creativecommons.org/licenses/by-sa/3.0/ . For authors follow each JSONL page URL to its History tab. From NaturalProofs by Welleck, Liu, Le Bras, Hajishirzi, Choi and Cho (2021), https://zenodo.org/records/4902289 . Wiki markup removed, equations and macros normalized, headings and spacing changed. Adaptations under CC BY-SA 3.0. Keep indexes with binaries.\n')
report=dict(source_sha256=fingerprint,stats=stats,rejected=reject,seed=5412,context=1024,dtype='<u2',tokenizer='gpt2',eos=50256,
            files={p.name:sha(p) for p in out.iterdir()})
(out/'manifest.json').write_text(json.dumps(report,indent=2,sort_keys=True))
print('verified',reject,flush=True)
