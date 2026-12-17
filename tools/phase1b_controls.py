"""Post-hoc typography and in-range controls. Frozen X64 only."""
from collections import defaultdict,Counter
import torch,tiktoken,re
from model import GPT,GPTConfig
from kv_cache import KVCache
torch.set_num_threads(4)
torch.set_grad_enabled(False)
assert not torch.cuda.is_available()
p,=inp.rglob('out/ckpt.pt')
with p.open('rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()==BASE['manifest']['checkpoint']
ck=torch.load(p,map_location='cpu',weights_only=False)
cfg=GPTConfig(**ck['config']['model'])
net=GPT(cfg).eval()
net.load_state_dict(ck['model'],strict=True)
del ck
assert sum(p.numel() for p in net.parameters())==147803904
enc=tiktoken.get_encoding('gpt2')
def form(k,x,y,style):
    expr={'copy':str(x*10+y),'add':f'{x} + {y}','multiply':f'{x} * {y}'}[k]
    ans={'copy':x*10+y,'add':x+y,'multiply':x*y}[k]
    if style=='compact': return expr.replace(' ','')+'=',str(ans)
    if style=='verbal':
        return {'copy':f'Repeat this number exactly: {ans}\nNumber:', 'add':f'What is {x} plus {y}?\nAnswer:', 'multiply':f'What is {x} times {y}?\nAnswer:'}[k],' '+str(ans)
    return expr+' =',' '+str(ans)
cases=defaultdict(list)
for k in ['copy','add','multiply']:
    for style in ['spaced','compact','verbal']:
        for demo in [False,True]:
            tag=k+'_'+style+('_two' if demo else '')
            for x in range(10):
                for y in range(10):
                    q,a=form(k,x,y,style)
                    # Use the same unused operands in all paired styles.
                    pairs=[(2,3),(4,2),(3,3),(5,2)]
                    ex=[form(k,i,j,style) for i,j in pairs if (x,y) not in ((i,j),(j,i))]
                    if demo: q=''.join(s+w+'\n' for s,w in ex[:2])+q
                    ids=enc.encode_ordinary(q)
                    cases[len(ids)].append((tag,ids,int(a),x,y))
tally=defaultdict(Counter)
freq=defaultdict(Counter)
n=0
with Path('/kaggle/working/control-outputs.jsonl').open('w') as f:
    for length,group in sorted(cases.items()):
        for j in range(0,len(group),32):
            batch=group[j:j+32]
            x=torch.tensor([s for _,s,*_ in batch])
            buf=KVCache(cfg.n_layer,len(batch),cfg.n_kv_head or cfg.n_head,cfg.n_embd//cfg.n_head,length+6,device='cpu')
            pieces=[]
            for step in range(5):
                logits=net.forward_with_cache(x,buf)[:,-1]
                assert torch.isfinite(logits).all()
                x=logits.argmax(-1,keepdim=True)
                pieces.append(x)
            for (tag,_,gold,u,v),seq in zip(batch,torch.cat(pieces,1).tolist()):
                text=enc.decode(seq)
                m=re.match(r'^\s*([0-9]+)(?![0-9]|[.][0-9]|/[0-9])',text)
                val=int(m[1]) if m else None
                t=tally[tag]
                t['n']+=1
                t['numeric']+=val is not None
                t['correct']+=val==gold
                t['nonzero_correct']+=val==gold and gold!=0
                if val is not None: freq[tag][val]+=1
                f.write(json.dumps([tag,u,v,gold,text,val])+'\n')
                n+=1
        print(n,flush=True)
assert n==1800 and all(t['n']==100 for t in tally.values())
result={k:dict(**t,most_frequent=freq[k].most_common(2)) for k,t in sorted(tally.items())}
Path('/kaggle/working/controls.json').write_text(json.dumps(result,indent=2))
print('controls complete',flush=True)
