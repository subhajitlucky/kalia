"""Score frozen N4 sign selection on crossed wording and role reversals."""
import hashlib
import json
import random
from pathlib import Path

from kalia_n4_equation_retrain import prompt, rule

PARENT = '91066de20d73a55ecbe330cebfd50c93b31ac486d9aa89641dfd46fa1127d2ad'
UPDATE = 'd75b8e66e1dfdc449f78b3cab645501c28a6199cdfc9b05daf378b4880e15052'
FRAMES = [
    ('{s} has {d} {r} tokens than {o}', '{s}, compared with {o}, has {d} {r} tokens'),
    ('{s} collected {d} {r} tokens than {o}', '{s}, relative to {o}, collected {d} {r} tokens'),
    ('{s} finished with {d} {r} tokens than {o}', '{s}, when measured against {o}, finished with {d} {r} tokens'),
    ('{s} received {d} {r} tokens than {o}', '{s}, in comparison with {o}, received {d} {r} tokens'),
    ('{s} counted {d} {r} tokens than {o}', '{s}, when compared to {o}, counted {d} {r} tokens'),
]


def build():
    rng = random.Random(481916)
    rows = []
    for g in range(50):
        a,b=rng.sample(['Ada','Leo','Nia','Kai','Maya','Omar'],2)
        n,d=rng.randint(25,140),rng.randint(2,19)
        more=(g//5)%2==0
        for rev in (False,True):
            for mode,frame in zip(('ordinary','interposed'),FRAMES[g%5]):
                statement=frame.format(s=a if rev else b,o=b if rev else a,d=d,r='more' if more else 'fewer')
                fact=f'{a} has {n} tokens'
                text='. '.join((fact,statement) if g%2 else (statement,fact))
                rows.append(dict(group=g,reverse=rev,wording=mode,template=g%5,n=n,d=d,
                                 q=f'{text}. How many tokens does {b} have?',plus=int(more!=rev)))
    return rows


def metrics(rows,p):
    assert len(rows)==len(p)==200
    ok=[r['plus']==v for r,v in zip(rows,p)]
    return dict(ordinary=sum(ok[::2]),interposed=sum(ok[1::2]),
                both_wordings=sum(a and b for a,b in zip(ok[::2],ok[1::2])),
                same_sign=sum(a==b for a,b in zip(p[::2],p[1::2])),
                both_roles_ordinary=sum(ok[i] and ok[i+2] for i in range(0,200,4)),
                both_roles_interposed=sum(ok[i+1] and ok[i+3] for i in range(0,200,4)),
                all_four=sum(all(ok[i:i+4]) for i in range(0,200,4)))


def digest(rows):
    return hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()


def main():
    import torch
    import tiktoken
    from model import GPT,GPTConfig
    torch.set_num_threads(4)
    def load(name,slug,sha):
        path,=[p for p in Path('/kaggle/input').rglob(name) if slug in p.parts]
        with path.open('rb') as f:
            assert hashlib.file_digest(f,'sha256').hexdigest()==sha
        return torch.load(path,map_location='cpu',weights_only=True)
    ck=load('equation-specialist.pt','kalia-n4-equation-retrain',PARENT)
    model=GPT(GPTConfig(**ck['config']['model'])).eval()
    model.load_state_dict(ck['model'])
    del ck
    rows=build()
    assert digest(rows)==SEALED
    enc=tiktoken.get_encoding('gpt2')
    ops=[enc.encode_ordinary(s) for s in (' -',' +')]
    assert all(len(x)==1 for x in ops)
    ids=[torch.tensor(enc.encode_ordinary(prompt(r))) for r in rows]
    arms={'rule':[rule(r) for r in rows]}
    with torch.inference_mode():
        for arm in ('parent','current'):
            if arm=='current':
                weights=load('last-attention.pt','kalia-n4-wording-transfer',UPDATE)
                assert set(weights)=={'attn.qkv.weight','attn.proj.weight'}
                model.blocks[-1].load_state_dict(weights,strict=False)
            preds=[]
            for start in range(0,len(ids),8):
                batch=ids[start:start+8]
                logits=model(torch.nn.utils.rnn.pad_sequence(batch,batch_first=True))[0]
                signs=logits[torch.arange(len(batch)),[len(x)-1 for x in batch]][:,[x[0] for x in ops]]
                preds.extend(signs.argmax(-1).tolist())
            arms[arm]=preds
    out=dict(test_sha=SEALED,parent_sha=PARENT,update_sha=UPDATE,
             metrics={a:metrics(rows,p) for a,p in arms.items()},predictions=arms)
    Path('shortcut-results.json').write_text(json.dumps(out,indent=2))
    print(out['metrics'],flush=True)

SEALED = 'e24177d8781f03fbaec9ab1864e20773969a6e48fa285fcefa2e91c888a5450d'
if __name__=='__main__':
    main()
