"""Kaggle CPU. Compact complete proofs plus a separately licensed curated reader."""
import hashlib,json,random,re,shutil
from pathlib import Path
import numpy as np
import tiktoken
root=Path('/kaggle/input')
if not root.is_dir() or list(Path('/dev').glob('nvidia*')):
    raise RuntimeError('Kaggle CPU only')
enc=tiktoken.get_encoding('gpt2')
def check(ok,what):
    if not ok:
        raise ValueError(what)
def digest(b):
    return hashlib.sha256(b).hexdigest()
def sha(p):
    return digest(p.read_bytes())

# Reviewed against the original statement and all displayed intermediate steps.
chosen={8889,16894,3831,2608,18343,5091,522,17106,1616,7619,13133,16094,
        5681,761,5290,10484,4519,5468,1651}
# Omit the empty-family edge case and an incomplete real-coordinate sentence.
chosen-={7619,1616}
classes={'ℝ':'a real number','ℂ':'a complex number','ℤ':'an integer','ℕ':'a positive integer',
         'ℕ₀':'a nonnegative integer','ℚ':'a rational number','Prime':'a prime number','_V':'a set'}
def sentence(s):
    # No reordering or dropped hypotheses. Only substitute complete tokens.
    s=re.sub(r'(?<!\S)belongs to (ℝ|ℂ|ℤ|ℕ₀|ℕ|ℚ|Prime|_V)(?!\S)',lambda m:'is '+classes[m[1]],s)
    for op,word in [(' x. ',' × '),(' -u ',' − '),(' = ',' equals '),(' ≠ ',' differs from '),
                    (' < ',' is less than '),(' ≤ ',' is at most ')]:
        s=s.replace(op,word)
    if s.startswith('( ') and s.endswith(' )') and s.count(' implies ')==1:
        a,b=s[2:-2].split(' implies ')
        if a.count('(')==a.count(')') and b.count('(')==b.count(')') and 'if and only if' not in s:
            return 'if '+a+', then '+b
    return s
def display(r):
    lines=r['text'].splitlines()
    result=[lines[0].split('. ',1)[1]]
    for line in lines[1:]:
        if line.startswith('Goal: '):
            result.append('Goal: '+sentence(line[6:]))
        elif line.startswith('Assume ('):
            a,b=line.split(') ',1)
            result.append(a+') '+sentence(b))
        elif line.startswith('   '):
            result.append('   '+sentence(line.strip()))
        else:
            result.append(line)
    return '\n'.join(result)

def accept(r):
    if not r['whole'] or len(r['rules'])<3:
        return False
    text=r['text']
    if 'Distinct variable pairs:' in text or 'Local variables' in text:
        return False
    if re.search(r'\x60|[_@#~]| [A-Za-z]{2,}\. [A-Z]\.|[|]|<\.|>\.|: [a-z]+ [a-z]+ [a-z]+ [a-z]+ [a-z]+ [a-z]+ [a-z]+ [a-z]+',text):
        return False
    formula=[s for s in text.splitlines() if s.startswith(('Goal','   ','Assume'))]
    if any(len(s)>112 or s.count('(')>5 for s in formula):
        return False
    if re.search(r'(?i)\b(?:lemma for|conjecture|shorter|shortening|obsolete|discouraged|example only|not used|unused|abbreviated|synonym)\b',text):
        return False
    return True

index,=root.rglob('references.bin')
refs=np.fromfile(index,dtype='<u8')
refs.sort()
pows=np.array([pow(1000003,i,1<<64) for i in range(13)],dtype=np.uint64)
def windows(ids):
    return np.lib.stride_tricks.sliding_window_view(ids,13).astype(np.uint64)@pows
def hit(ids):
    grams=windows(ids)
    return np.any(refs[np.searchsorted(refs,grams).clip(max=len(refs)-1)]==grams)
refs=np.unique(np.concatenate([refs]+[windows(np.fromfile(index.with_name('books-01-'+s+'.bin'),dtype='<u2')) for s in ['train','dev']]))
for folder,key,name in [('worked-01','a5f5126f77a6fc4f9e6d32d49af97d97e31c7e7052e939fa6a78da1a53b4a090','reader'),
                        ('annotated','beaf8d2d21a0f97329e643df51bf6321ce7b2f2f2b6ca2b13c1bbd672c94b5fd','steps')]:
    source,=root.rglob(folder+'/train.jsonl')
    check(sha(source)==key,'wrong parent')
    out=Path('/kaggle/working')/name
    out.mkdir()
    shutil.copyfile(source.with_name('NOTICE.txt'),out/'NOTICE.txt')
    if name=='steps':
        shutil.copyfile(source.with_name('LICENSE'),out/'LICENSE')
    with (out/'NOTICE.txt').open('a') as fp:
        fp.write('\nSelection for Kalia. In the Metamath subset, common predicates and conditional statements have been reformatted in controlled English. Refer to parent and original offsets in the index.\n')
    seen=set()
    documents=[]
    totals=0
    with (out/'train.bin').open('wb') as b,(out/'train.jsonl').open('w') as f:
        with source.open() as src:
            for r in map(json.loads,src):
                if name=='reader':
                    if r['id'] not in chosen:
                        continue
                    text=r['text']
                else:
                    if not accept(r):
                        continue
                    text=display(r)
                ids=np.asarray(enc.encode_ordinary(text),dtype='<u2')
                if len(ids)>1023 or hit(ids):
                    continue
                h=digest(text.encode())
                check(h not in seen and enc.decode(ids.tolist())==text,'text changed')
                seen.add(h)
                r.update(parent_offset=r['offset'],offset=b.tell()//2,length=len(ids),sha256=h,text=text)
                documents.append(r)
                totals+=len(r.get('rules',[]))
                b.write(ids.tobytes()+np.array([50256],dtype='<u2').tobytes())
                f.write(json.dumps(r,ensure_ascii=False)+'\n')
    if name=='reader':
        check({r['id'] for r in documents}==chosen,'reader mismatch')
    stream=np.fromfile(out/'train.bin',dtype='<u2')
    pos=0
    with (out/'train.jsonl').open() as f:
        for r in map(json.loads,f):
            end=pos+r['length']
            check(pos==r['offset'] and stream[end]==50256 and enc.decode(stream[pos:end].tolist())==r['text'],'boundary')
            pos=end+1
    check(pos==len(stream),'size')
    info=dict(records=len(documents),tokens=len(stream)-len(documents),parent=key,steps=totals,seed=5422,
              files={p.name:sha(p) for p in out.iterdir()},dtype='<u2',tokenizer='gpt2',eos=50256)
    print(name,info,flush=True)
    (out/(name+'.json')).write_text(json.dumps(info,indent=2))
    if name=='steps':
        sample=random.Random(5422).sample(documents,40)
        for i in range(0,40,10):
            (out.parent/('s'+str(i)+'.txt')).write_text('\n\n'.join(str(j)+' '+r['label']+' '+r['text'] for j,r in enumerate(sample[i:i+10],i+1)))
