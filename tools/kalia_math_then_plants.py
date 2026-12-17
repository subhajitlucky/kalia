"""Two sequential lessons. Fixed epochs and split wording; no test-set selection."""
import hashlib
import json
import random
from pathlib import Path
import torch
from torch import nn
from kalia_n4_equation_retrain import prompt
from kalia_n4_shortcut_test import PARENT

MATH = [
    [('received','compared with'),('saved','relative to'),('owns','in comparison with'),('collected','when compared to')],
    [('acquired','when measured against'),('kept','in contrast to'),('earned','in relation to')],
]
PLANTS = [
    [('takes up water from the soil','usually makes sugars in sunlight'),
     ('absorbs dissolved minerals underground','normally captures sunlight for photosynthesis'),
     ('anchors the plant in the soil','usually releases water vapor through stomata'),
     ('draws water in from moist ground','typically has a broad blade that catches light')],
    [('holds the growing plant firmly in the ground','usually contains the flat blade where light is captured'),
     ('takes in mineral nutrients from the surrounding soil','usually makes food using sunlight in a broad green blade'),
     ('absorbs moisture from the earth around the plant','typically loses water vapor through pores on its blade')],
]


def dataset():
    rng=random.Random(61209)
    rows=[]
    for task in ('math','plants'):
        for split in (0,1):
            if task=='math':
                for g in range((128,48)[split]):
                    a,b=rng.sample(['Aya','Moe','Bo','Nila','Pia','Rin'],2)
                    n,d=rng.randrange(31,140),rng.randrange(2,20)
                    more=bool((g//len(MATH[split]))%2)
                    rel='more' if more else 'fewer'
                    verb,prep=MATH[split][g%len(MATH[split])]
                    for reverse in (False,True):
                        s,o=(a,b) if reverse else (b,a)
                        for clause in (f'{s} {verb} {d} {rel} coins than {o}', f'{s}, {prep} {o}, {verb} {d} {rel} coins'):
                            q=f'{a} has {n} tokens. {clause.replace("coins","tokens")}. How many tokens does {b} have?'
                            rows.append(dict(task=task,split=split,text=prompt(dict(q=q,n=n)),label=int(more!=reverse),group=g))
            else:
                species=(('bean','sunflower','pea','tomato','pumpkin','cucumber'),('marigold','basil','spinach','radish'))[split]
                wrappers=(('In a growing {sp} plant, which part {f}?','Which part of a healthy {sp} plant {f}?'),
                          ('For a typical {sp} plant, name the part that {f}.',))[split]
                for sp in species:
                    for pair in PLANTS[split]:
                        for w in wrappers:
                            for label,f in enumerate(pair):
                                q=w.format(sp=sp,f=f)
                                rows.append(dict(task=task,split=split,text=q+'\nChoose root or leaf. Answer:',label=label))
    return rows


def main():
    import tiktoken
    from model import GPT,GPTConfig
    torch.manual_seed(61209)
    torch.set_num_threads(4)
    rows=dataset()
    digest=hashlib.sha256(json.dumps(rows,sort_keys=True).encode()).hexdigest()
    assert digest==SEALED
    path,=[p for p in Path('/kaggle/input').rglob('equation-specialist.pt') if 'kalia-n4-equation-retrain' in p.parts]
    with path.open('rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()==PARENT
    ck=torch.load(path,map_location='cpu',weights_only=True)
    model=GPT(GPTConfig(**ck['config']['model'])).eval()
    model.load_state_dict(ck['model']);del ck
    model.requires_grad_(False)
    last=model.blocks[-1]
    last.attn.qkv.requires_grad_(True);last.attn.proj.requires_grad_(True)
    params=[p for p in last.parameters() if p.requires_grad]
    enc=tiktoken.get_encoding('gpt2')
    ids=[torch.tensor(enc.encode_ordinary(r['text'])) for r in rows]
    lens=torch.tensor([len(x)-1 for x in ids])
    cache=[]
    with torch.no_grad():
        for x in nn.utils.rnn.pad_sequence(ids,batch_first=True).split(8):
            h=model.tok_emb(x)
            for b in model.blocks[:-1]: h=b(h)
            cache.append(h)
    cache=torch.cat(cache)
    ys=torch.tensor([r['label'] for r in rows])
    groups={(task,split):torch.tensor([i for i,r in enumerate(rows) if r['task']==task and r['split']==split]) for task in ('math','plants') for split in (0,1)}
    words={'math':[' -',' +'],'plants':[' root',' leaf']}
    heads={}
    for task,w in words.items():
        ids=[enc.encode_ordinary(v) for v in w]; assert all(len(v)==1 for v in ids)
        heads[task]=model.lm_head.weight[[v[0] for v in ids]].detach()
    def logits(task,idx):
        h=last(cache[idx])[torch.arange(len(idx)),lens[idx]]
        return 30*(nn.functional.linear(model.norm_f(h),heads[task])/30).tanh()
    @torch.no_grad()
    def evaluate():
        return {task:torch.cat([logits(task,i).argmax(-1) for i in groups[task,1].split(16)]).tolist() for task in words}
    scores={'parent':evaluate()}
    for task in ('math','plants'):
        opt=torch.optim.AdamW(params,lr=0.0002)
        idx=groups[task,0]
        unit=4 if task=='math' else 2
        for epoch in range(8):
            for g in torch.randperm(len(idx)//unit).split(4):
                batch=idx.reshape(-1,unit)[g].flatten()
                z=logits(task,batch)
                loss=nn.functional.cross_entropy(z,ys[batch],reduction='none').reshape(-1,unit).max(dim=1).values.mean()
                opt.zero_grad();loss.backward();nn.utils.clip_grad_norm_(params,1);opt.step()
        scores[task]=evaluate()
        torch.save({n:p.detach().clone() for n,p in last.named_parameters() if p.requires_grad}, task+'-weights.pt')
    Path('lesson-results.json').write_text(json.dumps(dict(parent=PARENT,digest=digest,scores=scores,rows=rows)))
    torch.save({'model':model.state_dict(),'config':{'model':vars(model.cfg)},'parent':PARENT},'math-plants.pt')

SEALED='7798108d97d5905c2da50920507b25a2fef0a8c26b9558aaf472d555b3ab14d9'
if __name__=='__main__':
    main()
