"""School math exam, rules baseline, and small scratch pilot (byte tokenizer)."""
import ast
import hashlib
import json
import math
import operator
import random
import re
from fractions import Fraction
from pathlib import Path

OPS={ast.Add:operator.add,ast.Sub:operator.sub,ast.Mult:operator.mul,ast.Div:operator.truediv}


def expression(s):
    """Return exact value and operation tree; allow commuted addition/multiplication."""
    if len(s)>160: raise ValueError('length')
    def visit(x):
        if isinstance(x,ast.Constant) and type(x.value) in (float,int):
            v=Fraction(str(x.value)); return v,str(v)
        if not isinstance(x,ast.BinOp) or type(x.op) not in OPS: raise ValueError('syntax')
        a,left=visit(x.left); b,right=visit(x.right)
        if type(x.op) in (ast.Add,ast.Mult): left,right=sorted([left,right])
        return OPS[type(x.op)](a,b),f'{type(x.op).__name__}({left},{right})'
    return visit(ast.parse(s.strip(),mode='eval').body)


def grade(pred,row):
    try:
        val,tree=expression(pred)
        return [tree==expression(row['eq'])[1],abs(float(val)-row['answer'])<1e-6]
    except (SyntaxError,ValueError,ZeroDivisionError,OverflowError): return [False,False]


def rules(q):
    nums=re.findall(r'\b\d+(?:\.\d+)?\b',q)
    if len(nums)!=2: return ''
    a,b=nums
    q=q.lower()
    if re.search(r'equally|split evenly|share evenly|per person',q): op='/'
    elif re.search(r'\beach\b|\bper\b',q): op='*'
    elif re.search(r'\bleft\b|\bremain|\bfewer\b|\bgave\b|how many more|difference',q): op='-'
    else: op='+'
    return a+op+b


def synthetic():
    rng=random.Random(61309); rows=[]
    for group in range(420):
        n,d=rng.sample(range(3,60),2)
        name,other=rng.sample(['Mina','Lee','Tara','Alex','Noor','Ben'],2)
        item=rng.choice(['coins','tiles','beads','shells','cards'])
        for q,eq,why in [
            (f'{name} has {n} {item}. {other} has {d} fewer than {name}. How many does {other} have?',f'{n}-{d}','Subtract the difference from the known count.'),
            (f'{other}, compared with {name}, owns {d} fewer {item}. {name} owns {n}. How many does {other} own?',f'{n}-{d}','The requested count is smaller.'),
            (f'{name} has {n} {item}. {name} has {d} fewer than {other}. How many does {other} have?',f'{n}+{d}','The requested count is larger by the difference.'),
            (f'{name} packs {n} bags with {d} {item} in each. How many {item} in all?',f'{n}*{d}','Multiply the number of bags by the count per bag.'),
            (f'{name} shares {n*d} {item} equally among {n} people. How many does each get?',f'{n*d}/{n}','Divide the total by the number of people.')]:
            if expression(eq)[0]<0: continue
            rows.append(dict(q=q,eq=eq,why=why,answer=float(expression(eq)[0])))
    return rows


def prefix(q): return 'Question: '+q+'\nEquation:'


def pilot():
    import torch
    import tiktoken
    from model import GPT,GPTConfig
    torch.set_num_threads(4);torch.manual_seed(713)
    rng=random.Random(713)
    dev=json.loads(Path('dev.json').read_text())
    data=synthetic()
    prose=Path('prose.txt').read_text()
    cfg=GPTConfig(vocab_size=257,n_layer=3,n_head=4,n_embd=128,context_len=256)
    model=GPT(cfg)
    opt=torch.optim.AdamW(model.parameters(),lr=0.001)
    def ids(s):return list(s.encode())
    history=[]
    for step in range(600):
        xs=[];ys=[]
        for _ in range(12):
            r=rng.choice(data)
            p=ids(prefix(r['q'])); end=ids(' '+r['eq']+'\n')
            if step<120:
                if rng.random()<0.35:
                    start=rng.randrange(len(prose)-175);seq=ids(prose[start:start+170])+[256]
                else:seq=p+end+ids(r['why'])+[256]
                target=seq[1:]
            else:
                seq=p+end+[256];target=[-100]*(len(p)-1)+end+[256]
            xs.append(torch.tensor(seq[:-1]));ys.append(torch.tensor(target))
        x=torch.nn.utils.rnn.pad_sequence(xs,batch_first=True,padding_value=256)
        y=torch.nn.utils.rnn.pad_sequence(ys,batch_first=True,padding_value=-100)
        logits=model(x)[0]
        loss=torch.nn.functional.cross_entropy(logits.flatten(0,1),y.flatten(),ignore_index=-100)
        opt.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1);opt.step()
        if step%100==0:history.append([step,float(loss.detach())])
    torch.save(dict(config={'model':vars(cfg)},model=model.state_dict(),tokenizer='utf8-byte-eos256'),'tiny-scratch.pt')
    def evaluate(m,encode,decode,eos,limit):
        m.eval();out=[]
        with torch.inference_mode():
            for row in dev:
                seq=encode(prefix(row['q']))[-(m.cfg.context_len-limit):]; gen=[]
                for _ in range(limit):
                    t=int(m(torch.tensor([seq+gen]))[0][0,-1].argmax())
                    if t==eos:break
                    gen.append(t)
                    if '\n' in decode(gen):break
                pred=decode(gen).split('\n')[0].strip()
                out.append(dict(id=row['id'],prediction=pred,grade=grade(pred,row)))
        return out
    arms={'scratch':evaluate(model,ids,lambda x:bytes(x).decode(errors='replace'),256,32)}
    path,=[p for p in Path('/kaggle/input').rglob('equation-specialist.pt') if 'kalia-n4-equation-retrain' in p.parts]
    with path.open('rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()=='91066de20d73a55ecbe330cebfd50c93b31ac486d9aa89641dfd46fa1127d2ad'
    ck=torch.load(path,map_location='cpu',weights_only=True)
    parent=GPT(GPTConfig(**ck['config']['model']));parent.load_state_dict(ck['model']);del ck
    enc=tiktoken.get_encoding('gpt2')
    arms['specialist']=evaluate(parent,enc.encode_ordinary,enc.decode,enc.eot_token,32)
    Path('pilot.json').write_text(json.dumps(dict(arms=arms,history=history,parameters=sum(p.numel() for p in model.parameters()))))
