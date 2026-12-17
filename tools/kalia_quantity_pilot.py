"""Select printed quantities, then compose a full expression using only selected slots."""
import ast
import hashlib
import json
import random
import re
from collections import Counter
from fractions import Fraction
from pathlib import Path

import torch
from torch import nn
from kalia_school_math import grade, rules, synthetic

NUM = re.compile(r'(?<![\w.])\d+(?:,\d{3})*(?:\.\d+)?(?!\w)')
FORMS = ('a+b','a-b','b-a','a*b','a/b','b/a','a+b+c','(a+b)*c','a*b+c','a*b-c','a-b+c')
SLOTS = 8
SHA = 'b788a20edb0b4dfbfa4a80d8e04d7689dacb88d2ed078149b7ad2da242152d2f'


def fields(q):
    values = []
    def slot(m):
        values.append(m[0].replace(',',''))
        return f' [{len(values)}] '
    text = NUM.sub(slot,q)
    ids = list((text+'\nEquation:').encode())
    return values, ids if len(ids)<=256 else ids[:96]+ids[-160:]


def compose(nums, mask, scores):
    vals = [n for n,k in zip(nums,mask) if k]
    if len(vals) not in (2,3): return ''
    allowed = range(6) if len(vals)==2 else range(6,len(FORMS))
    form=FORMS[max(allowed,key=lambda i:scores[i])]
    return form.translate(str.maketrans(dict(zip('abc',vals))))


def gold(eq,nums):
    tree=ast.parse(eq.strip(),mode='eval')
    leaves=Counter(Fraction(str(v.value)) for v in ast.walk(tree) if isinstance(v,ast.Constant))
    left=leaves.copy()
    mask=[]
    for n in nums:
        v=Fraction(n);take=left[v]>0;mask.append(take)
        if take:left[v]-=1
    return leaves,mask,not any(left.values())


def training():
    rng=random.Random(913)
    rows=[]
    for base in synthetic():
        q,eq=base['q'],base['eq']
        nums,_=fields(q)
        if len(set(nums))!=len(nums): continue
        if rng.random()<0.7:
            noise=rng.choice([i for i in range(2,90) if str(i) not in nums])
            other=f'A separate shelf holds {noise} books. '
            if rng.random()<0.5:q=other+q
            else:
                pos=q.rfind('.')+1;q=q[:pos]+' '+other+q[pos:].lstrip()
        rows.append((q,eq))
    for i in range(840):
        a,b,c=rng.sample(range(2,80),3)
        templates=[
            (f'A shop has {a} blue, {b} red and {c} green pens. How many altogether?',f'{a}+{b}+{c}'),
            (f'Each carton has {a} blue pens and {b} red pens. How many pens in {c} cartons?',f'({a}+{b})*{c}'),
            (f'A shop buys {a} boxes of {b} pens each and receives {c} extra pens. How many pens?',f'{a}*{b}+{c}'),
            (f'A shop buys {a} boxes of {b} pens each. It sells {c} pens. How many remain?',f'{a}*{b}-{c}'),
            (f'A shop begins with {a} pens, sells {b} and receives {c}. How many now?',f'{a}-{b}+{c}')]
        q,eq=templates[i%5]
        if i%5==4 and a<b or i%5==3 and a*b<c:continue
        rows.append((q,eq))
    return rows


class Solver(nn.Module):
    def __init__(self,model):
        super().__init__()
        self.model=model
        width=model.cfg.n_embd
        self.select=nn.Linear(width,SLOTS)
        self.combine=nn.Sequential(nn.Linear(width+SLOTS,width),nn.GELU(),nn.Linear(width,len(FORMS)))

    def encode(self,seqs):
        xs=[torch.tensor(s) for s in seqs]
        states=self.model.trunk_state(nn.utils.rnn.pad_sequence(xs,batch_first=True,padding_value=256))
        return states[torch.arange(len(xs)),[len(s)-1 for s in xs]]


def main():
    from model import GPT,GPTConfig
    torch.set_num_threads(4);torch.manual_seed(913);rng=random.Random(913)
    path,=Path('/kaggle/input').rglob('tiny-scratch.pt')
    with path.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==SHA
    ck=torch.load(path,map_location='cpu',weights_only=True)
    m=GPT(GPTConfig(**ck['config']['model']));m.load_state_dict(ck['model'])
    solver=Solver(m)
    train=[]
    for q,eq in training():
        nums,ids=fields(q); _,mask,ok=gold(eq,nums); assert ok
        selected=[n for n,k in zip(nums,mask) if k]
        form=eq
        form=NUM.sub(lambda match:'abc'[selected.index(match[0])],form)
        train.append((ids,mask+[False]*(SLOTS-len(mask)),FORMS.index(form),len(nums)))
    opt=torch.optim.AdamW(solver.parameters(),lr=0.0006)
    for _ in range(650):
        batch=rng.sample(train,16)
        h=solver.encode([b[0] for b in batch])
        masks=torch.tensor([b[1] for b in batch]).float()
        active=torch.arange(SLOTS)[None,:]<torch.tensor([b[3] for b in batch])[:,None]
        pick=nn.functional.binary_cross_entropy_with_logits(solver.select(h)[active],masks[active])
        form=solver.combine(torch.cat((h,masks),dim=1))
        loss=pick+nn.functional.cross_entropy(form,torch.tensor([b[2] for b in batch]))
        opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(solver.parameters(),1);opt.step()
    devpath=Path('dev.json')
    with devpath.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()=='73ec125fd8ed842429f6245a296922e6403939dc8ef5303ded5654d55a125051'
    rows=json.loads(devpath.read_text());out=[]
    solver.eval()
    with torch.inference_mode():
        for r in rows:
            nums,ids=fields(r['q']); h=solver.encode([ids])
            mask=(solver.select(h)[0]>0).tolist()[:min(len(nums),SLOTS)]
            def eq_from(ms):
                if len(ms)>SLOTS:return ''
                padded=torch.tensor([ms+[False]*(SLOTS-len(ms))]).float()
                return compose(nums,ms,solver.combine(torch.cat((h,padded),1))[0].tolist())
            pred=eq_from(mask)
            leaves,oracle,ok=gold(r['eq'],nums)
            oracle_pred=eq_from(oracle) if ok else ''
            picked=[n for n,k in zip(nums,mask) if k]
            out.append(dict(id=r['id'],numbers=nums,selected=picked,
                            selection_correct=Counter(map(Fraction,picked))==leaves,oracle_available=ok,
                            prediction=pred,grade=grade(pred,r),oracle_prediction=oracle_pred,oracle_grade=grade(oracle_pred,r)))
    torch.save(dict(state=solver.state_dict(),config=ck['config'],forms=FORMS),'quantity-solver.pt')
    Path('quantity-results.json').write_text(json.dumps(out,indent=2))

if __name__=='__main__':
    main()
