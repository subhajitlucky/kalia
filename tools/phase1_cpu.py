# Concatenated after the tasks, source manifests and 13-token hashing functions.
import numpy as np,requests,tiktoken,pyarrow.parquet as pq
from collections import Counter,defaultdict
start=time.monotonic()
out=Path('/kaggle/working')
def log(*args): print(round(time.monotonic()-start,1),*args,flush=True)
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def checked(name,h):
    p,=inp.rglob(name)
    assert sha(p)==h,name
    return p
def save(name,rows):
    p=out/name
    with p.open('w') as f:
        for r in rows: f.write(json.dumps(r,sort_keys=True,allow_nan=False)+'\n')
    return sha(p)
def index():
    parts=[]
    for name,h in [('books-01-train.bin',BOOKS['files']['train.bin']),('math-1024-train.bin',MM['files']['train.bin']),('lean-strict/train.bin',LEAN['files']['train.bin']),('exact-english/train.bin',EXACT['files']['train.bin']),('pilot.bin',PILOT['files']['pilot.bin'])]+[('mix/'+k+'-train.bin',MIX['files'][k+'-train.bin']) for k in 'EFGIRH']:
        a=np.fromfile(checked(name,h),dtype='<u2')
        for j in range(0,len(a),200000): parts.append(grams(a[j:j+200012]))
    return np.unique(np.concatenate(parts))
log('checking X64')
ckhash='29f67da88e66157c1d6910741876e82a071391e22ec3f123d4a6a39b7091e6d3'
path=checked('out/ckpt.pt',ckhash)
enc=tiktoken.get_encoding('gpt2')
token=enc.encode_ordinary
def one(v):
    ids=token(' '+str(v))
    assert len(ids)==1
    return ids[0]
assert len({one(i) for i in range(100)})==100
wiki=Path(tmp.name,'test.parquet')
wh='5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91'
download('test-00000-of-00001',wh,wiki)
log('checking training sources')
refs=index()
log('training index',len(refs))
def clean(prompt,key):
    ids=token(prompt)
    assert ids+[one(key)]==token(prompt+' '+str(key))
    return not hits(np.array(ids+[one(key)],dtype='<u2'),refs)
qs=list(questions(clean))
expected=dict(math=500,advanced=300,robotics=300,algorithms=300,logic=300,science=300,transfer=500)
assert Counter(r['domain'] for r in qs)==expected and len(set(r['prompt'] for r in qs))==2500
for j in range(0,2500,4):
    group=qs[j:j+4]
    assert all(set(r['choices'])=={x['answer'] for x in group} and r['block']==group[0]['block'] for r in group)
log('questions passed',expected)
lines=pq.read_table(wiki,columns=['text'])['text'].to_pylist()
ids=list(range(len(lines)))
random.Random(6189).shuffle(ids)
english=[]
seen=set()
for j in ids:
    s=lines[j].strip()
    if len(s)<350 or s.startswith('=') or '<unk>' in s: continue
    xx=token(s)
    if len(xx)<96: continue
    xx=xx[:96]
    if tuple(xx) in seen or hits(np.array(xx,dtype='<u2'),refs): continue
    try: enc.decode(xx,errors='strict')
    except UnicodeDecodeError: continue
    seen.add(tuple(xx))
    english.append(dict(line=j,ids=xx))
    if len(english)==500: break
assert len(english)==500,len(english)
del refs
manifest=dict(checkpoint=ckhash,wiki=wh,questions=save('private-questions.jsonl',qs),english=save('private-english.jsonl',english))
# Reserve these exact windows for future data builds.
np.unique(np.concatenate([grams(np.array(token(r['prompt'])+[one(r['answer'])],dtype='<u2')) for r in qs]+[grams(np.array(r['ids'],dtype='<u2')) for r in english])).astype('<u8').tofile(out/'phase1-refs.bin')
manifest['exclusions']=sha(out/'phase1-refs.bin')
log('frozen',manifest)
import torch
from model import GPT,GPTConfig
from kv_cache import KVCache
torch.set_num_threads(4)
torch.set_grad_enabled(False)
assert not torch.cuda.is_available()
torch.manual_seed(61403)
ck=torch.load(path,map_location='cpu',weights_only=False)
cfg=GPTConfig(**ck['config']['model'])
net=GPT(cfg).eval()
net.load_state_dict(ck['model'],strict=True)
del ck
assert sum(p.numel() for p in net.parameters())==147803904 and net.supports_kv_cache()
manifest.update(torch=str(torch.__version__),device='cpu',parameters=147803904)
log('model loaded')
groups=defaultdict(list)
for k,r in enumerate(qs):
    seq=token(r['prompt'])
    groups[len(seq)].append((k,seq))
pred={}
for length,group in sorted(groups.items()):
    for j in range(0,len(group),32):
        chunk=group[j:j+32]
        x=torch.tensor([s for k,s in chunk])
        cache=KVCache(cfg.n_layer,len(chunk),cfg.n_kv_head or cfg.n_head,cfg.n_embd//cfg.n_head,length+3,device='cpu')
        logits=net.forward_with_cache(x,cache)[:,-1].contiguous()
        assert torch.isfinite(logits).all()
        first=logits.argmax(-1)
        if not pred:
            baseline=net(x)[0][:,-1]
            assert torch.equal(baseline.argmax(-1),first)
        follow=net.forward_with_cache(first[:,None],cache)[:,-1].argmax(-1)
        if not pred: assert torch.equal(net(torch.cat([x,first[:,None]],1))[0][:,-1].argmax(-1),follow)
        ll=logits.log_softmax(-1)
        for b,(k,s) in enumerate(chunk):
            r=qs[k]
            opts=r['choices']
            scores=ll[b,[one(u) for u in opts]].tolist()
            choice=opts[scores.index(max(scores))]
            first_id=int(first[b])
            next_piece=enc.decode([int(follow[b])])
            piece=enc.decode([first_id])
            valid=piece.startswith(' ') and piece[1:].isascii() and piece[1:].isdigit() and not next_piece[:1].isdigit()
            pred[k]=dict(id=k,domain=r['domain'],method=r['method'],block=r['block'],choice=choice,scores=scores,
                ranked=int(choice==r['answer']),gold_nll=-scores[opts.index(r['answer'])],
                top1=int(first_id==one(r['answer'])),numeric=int(valid),prefix=piece+next_piece,
                greedy=int(first_id==one(r['answer']) and valid))
    log('questions scored',len(pred))
en=[]
for j in range(0,500,8):
    x=torch.tensor([[50256]+r['ids'] for r in english[j:j+8]])
    logits=net(x[:,:-1])[0]
    loss=torch.nn.functional.cross_entropy(logits.flatten(0,1),x[:,1:].reshape(-1),reduction='none').reshape(-1,96)
    assert torch.isfinite(loss).all()
    en.extend(dict(line=r['line'],nll=v) for r,v in zip(english[j:j+8],loss.double().mean(1).tolist()))
    del logits
    if j%80==0: log('passages scored',len(en))
assert len(pred)==2500 and len(en)==500
results=[pred[i] for i in range(2500)]
manifest.update(predictions=save('predictions.jsonl',results),losses=save('losses.jsonl',en))
def summary(rs):
    a=np.array([r['ranked'] for r in rs]).reshape(-1,4).mean(1)
    se=float(a.std(ddof=1)/math.sqrt(len(a)))
    return dict(n=len(rs),**{k:sum(r[k] for r in rs) for k in ('ranked','greedy','numeric','top1')},
      nll=float(np.mean([r['gold_nll'] for r in rs])),rank_ci95=[a.mean()-1.96*se,a.mean()+1.96*se],
      constant=sum(len({z['choice'] for z in rs[j:j+4]})==1 for j in range(0,len(rs),4)),
      perfect=int(sum(a==1)))
def groupby(field):
    return {k:summary([r for r in results if r[field]==k]) for k in sorted({r[field] for r in results})}
losses=np.array([r['nll'] for r in en])
report=dict(manifest=manifest,all=summary(results),domains=groupby('domain'),methods=groupby('method'),
    english=dict(n=len(en),targets=48000,nll=losses.mean(),perplexity=np.exp(losses.mean()),se=losses.std(ddof=1)/math.sqrt(len(en))),
    failure_modes=dict(non_numeric=sum(1-r['numeric'] for r in results),numeric_miss=sum(r['numeric']-r['greedy'] for r in results)),
    seconds=time.monotonic()-start)
(out/'phase1.json').write_text(json.dumps(report,indent=2,allow_nan=False))
log('complete',report['all'],report['english'])
