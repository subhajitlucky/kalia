"""Phase 1B. Private frozen X64 diagnostic."""
import re,torch,tiktoken,numpy as np,statistics
from collections import Counter,defaultdict
from model import GPT,GPTConfig
from kv_cache import KVCache
start=time.monotonic()
def log(*a): print(round(time.monotonic()-start,2),*a,flush=True)
out=Path('/kaggle/working')
M=BASE['manifest']
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def source(name,key):
    p,=inp.rglob(name)
    assert sha(p)==M[key]
    return p
def load(name,key):
    with source(name,key).open() as f: return list(map(json.loads,f))
qs=load('private-questions.jsonl','questions')
prev=load('predictions.jsonl','predictions')
assert len(qs)==len(prev)==2500
rng=random.Random(61404)
groups=sorted(j*25+i for j in range(25) for i in rng.sample(range(25),4))
ids=[4*g+k for g in groups for k in range(4)]
assert len(ids)==400 and all(qs[i]['block']==i//4==prev[i]['block'] and prev[i]['id']==i for i in ids)
def expression(r):
    v=list(map(int,re.findall(r'-?\d+',r['prompt'])))
    templates={
      'balance':'{} * {} - {}','reverse':'({1} - {0}) / 3','perimeter':'2 * ({} + {})',
      'remainder':'{} % {}','average':'({} + {} + {}) / 3',
      'determinant':'{0} * {3} - {1} * {2}','integral':'{0} * {3} * {3} / 2 + {1} * {3}',
      'torque':'{} * {}','acceleration':'{} + {} * {}','gear':'{0} * {2} / {1}',
      'ordering':'{} + {} + {}','sets':'{} - {} - {} + {}','wave':'{} * {}',
      'circuit':'{2} / ({0} + {1})','energy':'{} - {}','clock':'({0} + {3} * {4}) % 24'}
    if r['method'] not in templates: return None
    s=templates[r['method']].format(*v)
    assert re.fullmatch(r'[0-9 ()+*/%\-]+',s) and eval(s,{'__builtins__':{}})==r['answer'],(s,r['method'])
    return s
eq={i:expression(qs[i]) for i in ids}
sub=[i for i in ids if eq[i]]
assert len(sub)==256
def prompt(q): return 'Q: '+q+'\nAnswer:'
def demos():
    pool=set(r['prompt'] for r in qs)
    result={}
    for j in list(range(6))+list(range(7,25)):
        for _ in range(1000):
            ex=family(j,rng)(rng.randint(1,35))
            if not ex: continue
            m,q,y=ex
            if q in pool or not 1<=y<=99: continue
            e=expression(dict(method=m,prompt=q,answer=y))
            if not e: break
            pool.add(q)
            result.setdefault(m,[]).append((q,e,y))
            if len(result[m])==2: break
    assert len(result)==16 and all(len(v)==2 for v in result.values())
    return result
examples=demos()
arms=defaultdict(dict)
for i in ids:
    r=qs[i]
    q=r['prompt']
    arms['original'][i]=q
    arms['answer_cue'][i]=prompt(q)
    arms['numeric_instruction'][i]='Give just one whole number.\n'+prompt(q)
    arms['mixed_examples'][i]='Q: 80 plus 39 is\nAnswer: 119\nQ: 140 minus 17 is\nAnswer: 123\n'+prompt(q)
    arms['mixed_worked'][i]='Q: 80 plus 39 is\nWork: 80 + 39 = 119\nAnswer: 119\nQ: 140 minus 17 is\nWork: 140 - 17 = 123\nAnswer: 123\n'+prompt(q)
    for shift in (0,1):
        opts=r['choices'][shift:]+r['choices'][:shift]
        arms['options'+str(shift)][i]='Q: '+q+'\nChoices: '+', '.join(map(str,opts))+'\nAnswer:'
    arms['scratch'][i]='Q: '+q+'\nWork it out step by step.\nSolution:'
    if eq[i]:
        arms['equation'][i]=eq[i]+' ='
        arms['given_setup'][i]='Q: '+q+'\nCalculation: '+eq[i]+' ='
        for worked in (False,True):
            text=''
            for question,calc,y in examples[r['method']]:
                text+='Q: '+question+'\n'+(f'Calculation: {calc} = {y}\n' if worked else '')+f'Answer: {y}\n'
            arms['matched_worked' if worked else 'matched_examples'][i]=text+prompt(q)
# 100 positive-copy and 100 elementary arithmetic controls per format.
tests={}
for a in range(10):
    for b in range(10):
        i=3000+10*a+b
        for label,q,y in [('copy',f'{10*a+b} =',10*a+b),('add',f'{a} + {b} =',a+b),('multiply',f'{a} * {b} =',a*b)]:
            tests[label,i]=y
            arms[label][i]=q
            arms[label+'_demo'][i]=dict(copy='142 = 142\n103 = 103\n',add='21 + 10 = 31\n12 + 15 = 27\n',multiply='11 * 10 = 110\n12 * 11 = 132\n')[label]+q
log('designed',[(k,len(v)) for k,v in arms.items()])
torch.set_num_threads(4)
torch.set_grad_enabled(False)
torch.manual_seed(61404)
assert not torch.cuda.is_available()
enc=tiktoken.get_encoding('gpt2')
tok=enc.encode_ordinary
nums=[tok(' '+str(x)) for x in range(100)]
assert all(len(ns)==1 for ns in nums)
nums=[ns[0] for ns in nums]
ck=torch.load(source('out/ckpt.pt','checkpoint'),map_location='cpu',weights_only=False)
cfg=GPTConfig(**ck['config']['model'])
net=GPT(cfg).eval()
net.load_state_dict(ck['model'],strict=True)
del ck
assert net.supports_kv_cache() and sum(p.numel() for p in net.parameters())==147803904
log('checkpoint loaded')
# Discard unused prefill positions only at the vocabulary projection.
def last_only(module,args): return (args[0][:,-1:,:],)
probe=torch.tensor([tok('For the following calculation, 2 + 5 =')])
check=net(probe)[0][:,-1]
hook=net.lm_head.register_forward_pre_hook(last_only)
def cache(n,length):
    return KVCache(cfg.n_layer,n,cfg.n_kv_head or cfg.n_head,cfg.n_embd//cfg.n_head,length,device='cpu')
fast=net.forward_with_cache(probe,cache(1,64))[:,-1]
assert torch.allclose(fast,check,atol=.001,rtol=.001)
def run(name,prompts):
    grouped=defaultdict(list)
    for i,s in prompts.items(): grouped[len(tok(s))].append((i,tok(s)))
    rows={}
    for length,items in sorted(grouped.items()):
        for j in range(0,len(items),32):
            batch=items[j:j+32]
            n=len(batch)
            buf=cache(n,length+48)
            def step(x): return net.forward_with_cache(x,buf)[:,-1]
            logits=step(torch.tensor([s for i,s in batch]))
            notes=['']*n
            if name=='scratch':
                pieces=[]
                for _ in range(32):
                    nxt=logits.argmax(-1)
                    pieces.append(nxt)
                    logits=step(nxt[:,None])
                notes=[enc.decode(a) for a in torch.stack(pieces,1).tolist()]
                for u in tok('\nAnswer:'):
                    logits=step(torch.full((n,1),u,dtype=torch.long))
            assert torch.isfinite(logits).all()
            first=logits.argmax(-1)
            second=step(first[:,None]).argmax(-1)
            ll=logits.log_softmax(-1)
            for b,(i,_) in enumerate(batch):
                y=qs[i]['answer'] if i<2500 else tests[name.removesuffix('_demo'),i]
                a=int(first[b])
                s=enc.decode([a])
                t=enc.decode([int(second[b])])
                valid=s.startswith(' ') and s[1:].isascii() and s[1:].isdigit() and not t[:1].isdigit()
                r=dict(idx=i,first=s,next=t,numeric=int(valid),correct=int(valid and a==nums[y]),
                    nll=-float(ll[b,nums[y]]),numeric_mass=float(ll[b,nums].exp().sum()),notes=notes[b])
                if i<2500:
                    opts=qs[i]['choices']
                    scores=ll[b,[nums[k] for k in opts]].tolist()
                    best=opts[scores.index(max(scores))]
                    r.update(choice=best,ranked=int(best==y),scores=scores,copy=int(valid and int(s) in map(int,re.findall(r'-?\d+',qs[i]['prompt']))))
                rows[i]=r
    assert rows.keys()==prompts.keys()
    return rows
def ci(x):
    # Four neighboring rows share the same candidate set and test construction.
    a=np.asarray(x,dtype=float).reshape(-1,4).mean(1)
    d=1.96*a.std(ddof=1)/math.sqrt(len(a))
    return [float(a.mean()),float(a.mean()-d),float(a.mean()+d)]
def stats(rows,base=None):
    ix=sorted(rows)
    n=len(ix)
    rs=[rows[i] for i in ix]
    c=sum(r['correct'] for r in rs)
    valid=sum(r['numeric'] for r in rs)
    result=dict(n=n,correct=c,numeric=valid,mean_nll=statistics.mean(r['nll'] for r in rs),
        mean_numeric_mass=statistics.mean(r['numeric_mass'] for r in rs),max_first_count=max(Counter(r['first'] for r in rs).values()))
    if ix[0]>=2500: return result
    assert all(ix[j+3]==ix[j]+3 and ix[j]%4==0 for j in range(0,n,4))
    near=[min(qs[i]['choices'],key=lambda k:abs(k-int(re.findall(r'-?\d+',qs[i]['prompt'])[-1])))==qs[i]['answer'] for i in ix]
    result.update(ranked=sum(r['ranked'] for r in rs),constant=sum(len({r['choice'] for r in rs[j:j+4]})==1 for j in range(0,n,4)),
                  perfect=sum(all(r['ranked'] for r in rs[j:j+4]) for j in range(0,n,4)),
                  near=sum(near),copies=sum(r['copy'] for r in rs),
                  rank_minus_near=ci([r['ranked']-int(h) for r,h in zip(rs,near)]))
    if base is not None:
        for key in ('correct','numeric','ranked','nll'):
            result['delta_'+key]=ci([rows[i][key]-base[i][key] for i in ix])
    return result
report=dict(seed=61404,manifest=M,torch=str(torch.__version__),arms={},equation_subset={})
answers={}
with (out/'private-results.jsonl').open('w') as f:
    for name,ps in arms.items():
        rows=run(name,ps)
        answers[name]=rows
        if name=='original':
            assert all(rows[i]['choice']==prev[i]['choice'] and rows[i]['correct']==prev[i]['greedy'] and rows[i]['numeric']==prev[i]['numeric'] for i in ids)
        summary=stats(rows,answers['original'])
        report['arms'][name]=summary
        if set(sub)<=rows.keys():
            report['equation_subset'][name]=stats({i:rows[i] for i in sub},answers['original'])
        for i,r in rows.items(): f.write(json.dumps(dict(arm=name,prompt=ps[i],**r))+'\n')
        f.flush()
        log(name,summary['n'],summary['numeric'],summary['correct'],summary.get('ranked'))
hook.remove()
def compare(a,b,ix):
    return {k:ci([answers[a][i][k]-answers[b][i][k] for i in ix]) for k in ('correct','numeric','ranked','nll')}
report['contrasts']={a+'_'+b:compare(a,b,ix) for a,b,ix in [('scratch','answer_cue',ids),('mixed_worked','mixed_examples',ids),('matched_worked','matched_examples',sub),('given_setup','equation',sub),('equation','answer_cue',sub)]}
report['rotation']=dict(changed=sum(answers['options0'][i]['choice']!=answers['options1'][i]['choice'] for i in ids),
    both_correct=sum(answers['options0'][i]['ranked']*answers['options1'][i]['ranked'] for i in ids))
report['steps']=dict(eos=sum('<|endoftext|>' in r['notes'] for r in answers['scratch'].values()),contains_number=sum(bool(re.search(r'\d',r['notes'])) for r in answers['scratch'].values()))
report['errors']={}
for name,rows in answers.items():
    err=Counter()
    for i,r in rows.items():
        if r['correct']: continue
        if not r['numeric']:
            label='whitespace' if not r['first'].strip() else 'other_format'
        elif r.get('copy'): label='input_value'
        else: label='other_number'
        err[label]+=1
    report['errors'][name]=err
report['elapsed']=time.monotonic()-start
report['predictions']=sha(out/'private-results.jsonl')
(out/'diagnosis.json').write_text(json.dumps(report,indent=2,allow_nan=False))
log('complete')
