from collections import Counter
from pathlib import Path
import hashlib,json,random,re,shutil
root=Path('/kaggle/input')
if not root.exists() or list(Path('/dev').glob('nvidia*')):
    raise RuntimeError('Kaggle CPU only')
src,=root.rglob('english-02/train.jsonl')
def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def check(ok):
    if not ok:
        raise ValueError('integrity')
check(sha(src)=='ba7e1e3e89e661ffaf064b3b5fd068bc7fa10d31f03f7f5f19ae692287fa98e6')
check(sha(src.with_suffix('.bin'))=='a8b7d37c528921637e668d0d75bd1f8811b8b5ee6f2e5bc2fa676d8c7a9839ab')
data=src.with_suffix('.bin').read_bytes()
rows=list(map(json.loads,src.read_text().splitlines()))
old={r['answer']['Id'] for r in random.Random(5402).sample(rows,40)}
count=Counter(r['answer']['OwnerUserId'] for r in rows if int(r['answer']['Score'])>=5)
def choose(r):
    a,q=r['answer'],r['question']
    prompt,sol=r['text'].split('\n\nSolution\n',1)
    return (int(a['Score'])>=7 and int(q['Score'])>=2 and count[a['OwnerUserId']]>=3 and
            a['Id'] not in old and len(sol)>len(prompt) and
            not re.search(r"(?i)\b(?:i|my|we tried|help|can you|intuiti\w*|anyone|someone|attempt|useful|exercise|supposed|hint|presumably|apparently|suggest|easy|should|there is a typo|textbook|probably|think|guess|book|maybe|immediate)\b",prompt) and
            not re.search(r"(?i)\b(?:perhaps|maybe|exercise|you can|leave|omitted|partial answer|sketch|i think|i guess|details|i suspect|up to you|i believe|easy to|one can show|you should|try|clear that|i hope)\b",sol))
kept=list(filter(choose,rows))
print('shortlist',len(kept),flush=True)
out=Path('/kaggle/working/prose')
out.mkdir()
shutil.copyfile(src.with_name('NOTICE.txt'),out/'NOTICE.txt')
with (out/'train.bin').open('wb') as b,(out/'train.jsonl').open('w') as f:
    for r in kept:
        off,n=r['offset'],r['length']
        chunk=data[2*off:2*(off+n+1)]
        check(len(chunk)==2*n+2 and int.from_bytes(chunk[-2:],'little')==50256)
        r.update(parent_offset=off,offset=b.tell()//2)
        b.write(chunk)
        f.write(json.dumps(r,ensure_ascii=False)+'\n')
packed=(out/'train.bin').read_bytes()
for r in map(json.loads,(out/'train.jsonl').read_text().splitlines()):
    i,j,n=r['parent_offset']*2,r['offset']*2,2*(r['length']+1)
    check(data[i:i+n]==packed[j:j+n] and hashlib.sha256(r['text'].encode()).hexdigest()==r['sha256'])
sample=random.Random(5430).sample(kept,40)
for i in range(0,40,10):
    (out.parent/('p'+str(i)+'.txt')).write_text('\n\n'.join(str(j)+' '+r['answer']['Id']+' '+r['text'] for j,r in enumerate(sample[i:i+10],i+1)))
report=dict(records=len(kept),tokens=len(packed)//2-len(kept),parent=sha(src),seed=5430,files={p.name:sha(p) for p in out.iterdir()})
print(report)
(out/'prose.json').write_text(json.dumps(report,indent=2))
