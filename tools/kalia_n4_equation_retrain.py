"""Train a private N4 equation specialist, exporting a standard GPT checkpoint."""
import hashlib
import json
import random
import re
from pathlib import Path

import torch
from torch import nn
from kalia_n4_role_adapter import SHA, NAMES, score

# Comparative clauses and independent inventory clauses use disjoint split wording.
FRAMES = {
    'train': (
        "{s} has {d} {r} than {o}", "{s} counted {d} {r} than {o}",
        "Compared with {o}, {s} has {d} {r}", "{s} has {d} {r} in total than {o}",
        "Relative to {o}, {s} collected {d} {r}", "{s} received {d} {r} than {o} did",
        "The count for {s} is {d} {r} than the count for {o}", "{s} got {d} {r} than {o}"),
    'dev': ("When compared with {o}, {s} counted {d} {r}", "{s} reports {d} {r} than {o}"),
    'test': ("{s} ended the day with {d} {r} than {o}", "Taking {o} as a reference, {s} recorded {d} {r}",
             "The tally belonging to {s} is {d} {r} than that of {o}", "In contrast with {o}, {s} finished with {d} {r}")
}


def make(split, count, seed, frames=None):
    rng = random.Random(seed)
    rows = []
    names = NAMES if split != 'test' else ('Nora','Eli','Ravi','Uma','Zoe','Ari')
    for i in range(count):
        a,b = rng.sample(names,2)
        n,d = rng.randrange(20,130),rng.randrange(1,18)
        more = rng.choice([True,False])
        before = rng.choice([True,False])
        inventory = f"{a} has {n} tokens"
        choices = (frames or FRAMES)[split]
        frame = choices[i % len(choices)]
        for inverse in (False,True):
            rel=frame.format(s=a if inverse else b,o=b if inverse else a,d=d,r='more' if more else 'fewer')
            clauses = (inventory,rel) if before else (rel,inventory)
            q='. '.join(clauses)+f". How many tokens does {b} have?"
            rows.append(dict(q=q,n=n,d=d,plus=int(more!=inverse),split=split,pair=i))
    return rows


def prompt(row):
    # The final question explicitly names the target; normalize names without labels.
    q=row['q']
    target=re.search(r'How many tokens does (\w+) have\?$',q).group(1)
    known=re.search(r'(\w+) has \d+ tokens\b',q).group(1)
    q=re.sub(r'\b('+re.escape(known)+'|'+re.escape(target)+r')\b',
             lambda m:'Alex' if m[0]==target else 'Bob',q)
    return f"Q: {q}\nEquation: {row['n']}"


def rule(row):
    q=prompt(row)
    subj=re.findall(r'Alex|Bob', q[:re.search(r'\b(more|fewer)\b',q).start()])[-1]
    return int((re.search(r'\bmore\b',q) is not None)==(subj=='Alex'))


def main(*, splits=None, parent_name=None, parent_sha=SHA, retention=()):
    import tiktoken
    from model import GPT,GPTConfig
    torch.set_num_threads(4)
    torch.manual_seed(9103)
    train,dev,test=splits or [make(s,n,seed) for s,n,seed in [('train',512,9131),('dev',64,9104),('test',128,9105)]]
    rows=train+dev+test+list(retention)
    assert len({r['q'] for r in rows})==len(rows)
    def digest(obj):
        return hashlib.sha256(json.dumps(obj,sort_keys=True).encode()).hexdigest()
    Path('dataset.json').write_text(json.dumps(rows))
    if parent_name:
        path, = Path('/kaggle/input').rglob(parent_name)
    else:
        path,=[p for p in Path('/kaggle/input').rglob('ckpt.pt') if 'kalia-n4-train-b' in p.parts and p.parent.name=='n4out']
    with path.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==parent_sha
    ck=torch.load(path,map_location='cpu',weights_only=False)
    cfg=ck['config']
    model=GPT(GPTConfig(**cfg['model']))
    model.load_state_dict(ck['model'])
    del ck
    model.eval().requires_grad_(False)
    enc=tiktoken.get_encoding('gpt2')
    operator_ids=[enc.encode_ordinary(t) for t in (' -',' +')]
    assert all(len(t)==1 for t in operator_ids)
    # Train native last-block attention matrices; keep the existing operator rows tied.
    weights=model.lm_head.weight[[t[0] for t in operator_ids]].detach()
    ids=[torch.tensor(enc.encode_ordinary(prompt(r))) for r in rows]
    lens=torch.tensor([len(x)-1 for x in ids])
    x=nn.utils.rnn.pad_sequence(ids,batch_first=True)
    cache=[]
    with torch.no_grad():
        for batch in x.split(12):
            h=model.tok_emb(batch)
            for block in model.blocks[:-1]:
                h=block(h)
            cache.append(h)
    cache=torch.cat(cache)
    last=model.blocks[-1]
    last.attn.qkv.requires_grad_(True)
    last.attn.proj.requires_grad_(True)
    params=[p for p in last.parameters() if p.requires_grad]
    y=torch.tensor([r['plus'] for r in rows])
    def logits(idx):
        h=last(cache[idx])[torch.arange(len(idx)),lens[idx]]
        z=nn.functional.linear(model.norm_f(h),weights)
        return 30*(z/30).tanh()
    @torch.no_grad()
    def predict(start,count):
        return torch.cat([logits(idx).argmax(-1) for idx in torch.arange(start,start+count).split(16)]).tolist()
    split=len(train)+len(dev)
    frozen=predict(split,len(test))
    prior_retention=predict(split+len(test),len(retention)) if retention else []
    opt=torch.optim.AdamW(params,lr=0.0003)
    best=(-1,-1)
    history=[]
    for epoch in range(10):
        for pair in torch.randperm(len(train)//2).split(12):
            idx=torch.stack((2*pair,2*pair+1),dim=1).flatten()
            z=logits(idx)
            signed=(z[:,1]-z[:,0])*(2*y[idx]-1)
            loss=nn.functional.cross_entropy(z,y[idx])+0.25*nn.functional.softplus(-signed.reshape(-1,2).sum(dim=1)).mean()
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(params,1)
            opt.step()
        v=score(predict(len(train),len(dev)),dev)
        history.append(v)
        print('epoch',epoch+1,v,flush=True)
        if (v['pairs'],v['correct'])>best:
            best=(v['pairs'],v['correct'])
            state={k:p.detach().clone() for k,p in last.named_parameters() if p.requires_grad}
            best_epoch=epoch+1
    last.load_state_dict(state,strict=False)
    trained=predict(split,len(test))
    report=dict(base_sha=parent_sha,test_sha=digest(test),dataset_sha=digest(rows),best_epoch=best_epoch,
                trainable=sum(p.numel() for p in params),dev_history=history,
                train=score(predict(0,len(train)),train),test_frozen=score(frozen,test),
                test_trained=score(trained,test),test_rules=score([rule(r) for r in test],test))
    if retention:
        after=predict(split+len(test),len(retention))
        report.update(retention_before=score(prior_retention,retention),retention_after=score(after,retention))
        Path('retention.json').write_text(json.dumps(dict(before=prior_retention,after=after)))
        torch.save(state,'last-attention.pt')
    torch.save({'config':cfg,'model':model.state_dict(),'specialist':report},'equation-specialist.pt')
    Path('results.json').write_text(json.dumps(dict(report=report,trained=trained,frozen=frozen)))
    print(report,flush=True)

if __name__=='__main__':
    main()
