"""CPU pilot. Cache frozen prefix states and fit rank-8 LoRA in the last block."""
import copy
import hashlib
import json
import random
import re
from pathlib import Path

import torch
from torch import nn

SHA = "b9f6dff3c3cbce534cfb54f8c3fc04b41aadd08914471d1841934f681a03ecf5"
NAMES = ("Ana", "Dev", "Tara", "Lee", "Mira", "Sam", "Ivo", "Lina")
TRAIN = (
    "{a} has {n} cards. {s} has {d} {r} cards than {o}. How many cards does {b} have?",
    "{s} holds {d} {r} coins than {o}. {a} holds {n} coins. Find the count for {b}.",
    "{a} picked {n} pears. Compared with {o}, {s} picked {d} {r} pears. How many did {b} pick?",
    "{a} owns {n} pens. Relative to {o}, {s} owns {d} {r} pens. Find the total for {b}.",
)
DEV = ("{a} collected {n} pins. {s} collected {d} {r} pins than {o}. What is the count for {b}?",)
TEST = (
    "{a} packed {n} maps. The number packed by {s} is {d} {r} than the number packed by {o}. How many maps did {b} pack?",
    "Compared to {o}, {s} gathered {d} {r} shells. If {a} gathered {n} shells, what was the total for {b}?",
    "{s} received {d} {r} tickets than {o}. Given that {a} received {n} tickets, determine the number received by {b}.",
    "{a} counted {n} flags. In comparison with {o}, {s} counted {d} {r} flags. What is the count for {b}?",
)


def examples(frames, pairs, seed):
    rng = random.Random(seed)
    rows = []
    for i in range(pairs):
        a,b = rng.sample(NAMES, 2)
        n,d = rng.randrange(16,99),rng.randrange(2,15)
        more = (i // len(frames)) % 2 == 0
        for reverse in (False,True):
            q = frames[i%len(frames)].format(a=a,b=b,n=n,d=d,r="more" if more else "fewer",
                                             s=a if reverse else b,o=b if reverse else a)
            rows.append(dict(q=q, prompt=f"Q: {q}\nEquation: {n}", plus=int(more != reverse),
                             template=i%len(frames)))
    return rows


def rule(q):
    # Identify the smaller/larger holder and the requested holder from the text.
    names = re.findall(r'\b(?:' + '|'.join(NAMES) + r')\b', q)
    relation = re.search(r'\b(more|fewer)\b', q)
    before = q[:relation.start()]
    subject = re.findall(r'\b(?:' + '|'.join(NAMES) + r')\b', before)[-1]
    return int((relation.group() == 'more') == (subject == names[-1]))


class LoRA(nn.Module):
    def __init__(self, linear):
        super().__init__()
        self.base = linear
        self.down = nn.Linear(linear.in_features,8,bias=False)
        self.up = nn.Linear(8,linear.out_features,bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self,x):
        return self.base(x) + self.up(self.down(x))


def score(pred,rows):
    ok=[int(p)==r['plus'] for p,r in zip(pred,rows,strict=True)]
    return dict(correct=sum(ok),pairs=sum(a and b for a,b in zip(ok[::2],ok[1::2])),
                total_pairs=len(ok)//2)


def main():
    import tiktoken
    from model import GPT,GPTConfig
    torch.manual_seed(8327)
    torch.set_num_threads(4)
    train,dev,test = examples(TRAIN,320,8327),examples(DEV,64,8328),examples(TEST,120,8329)
    rows=train+dev+test
    assert len({r['q'] for r in rows})==len(rows)
    test_hash=hashlib.sha256(json.dumps(test,sort_keys=True).encode()).hexdigest()
    path,=[p for p in Path('/kaggle/input').rglob('ckpt.pt') if 'kalia-n4-train-b' in p.parts and p.parent.name=='n4out']
    with path.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==SHA
    ck=torch.load(path,map_location='cpu',weights_only=False)
    model=GPT(GPTConfig(**ck['config']['model']))
    model.load_state_dict(ck['model'])
    del ck
    model.eval().requires_grad_(False)
    enc=tiktoken.get_encoding('gpt2')
    tokens=[enc.encode_ordinary(s) for s in (' -',' +')]
    assert all(len(t)==1 for t in tokens)
    weights=model.lm_head.weight[[t[0] for t in tokens]].detach()
    ids=[torch.tensor(enc.encode_ordinary(r['prompt'])) for r in rows]
    lengths=torch.tensor([len(x)-1 for x in ids])
    inputs=nn.utils.rnn.pad_sequence(ids,batch_first=True)
    cached=[]
    with torch.no_grad():
        for x in inputs.split(8):
            h=model.tok_emb(x)
            for block in model.blocks[:-1]:
                h=block(h)
            cached.append(h)
    cache=torch.cat(cached)
    last=model.blocks[-1]
    last.attn.qkv=LoRA(last.attn.qkv)
    last.attn.proj=LoRA(last.attn.proj)
    params=[p for p in last.parameters() if p.requires_grad]
    def predict(idx):
        h=last(cache[idx])[torch.arange(len(idx)),lengths[idx]]
        logits=nn.functional.linear(model.norm_f(h),weights)
        return 30*(logits/30).tanh()
    @torch.no_grad()
    def classify(start,count):
        return torch.cat([predict(i).argmax(-1) for i in torch.arange(start,start+count).split(16)]).tolist()
    labels=torch.tensor([r['plus'] for r in rows])
    test_start=len(train)+len(dev)
    frozen=classify(test_start,len(test))
    optimizer=torch.optim.AdamW(params,lr=0.001)
    best=(-1,-1);history=[]
    for epoch in range(8):
        for pairs in torch.randperm(len(train)//2).split(8):
            idx=torch.stack((2*pairs,2*pairs+1),dim=1).flatten()
            logits=predict(idx)
            loss=nn.functional.cross_entropy(logits,labels[idx])
            optimizer.zero_grad();loss.backward()
            nn.utils.clip_grad_norm_(params,1.)
            optimizer.step()
        m=score(classify(len(train),len(dev)),dev)
        history.append(m)
        key=(m['pairs'],m['correct'])
        if key>best:
            best=key
            state={n:p.detach().clone() for n,p in last.named_parameters() if p.requires_grad}
            best_epoch=epoch+1
    last.load_state_dict(state,strict=False)
    adapted=classify(test_start,len(test))
    rules=[rule(r['q']) for r in test]
    report=dict(sha=SHA,test_hash=test_hash,trainable=sum(p.numel() for p in params),
                dev_history=history,best_epoch=best_epoch,frozen=score(frozen,test),
                adapter=score(adapted,test),rules=score(rules,test))
    for r,f,a,b in zip(test,frozen,adapted,rules):
        r.update(frozen=f,adapter=a,rule=b)
    torch.save(state,'role-lora.pt')
    Path('role-results.json').write_text(json.dumps(dict(report=report,rows=test)))
    print(report,flush=True)

if __name__=='__main__':
    main()
