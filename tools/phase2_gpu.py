"""Kaggle only, private X64 controlled continuation. No upload."""
import numpy as np,torch,tiktoken,random,gc,math
from model import GPT,GPTConfig
from collections import defaultdict
start=time.monotonic()
out=Path('/kaggle/working')
assert torch.cuda.is_available()
torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
dev='cuda:0'
def log(*a): print(round(time.monotonic()-start,1),*a,flush=True)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def checked(name,h):
    p,=inp.rglob(name)
    assert sha(p)==h,name
    return p
def read(p):
    with p.open() as f: yield from map(json.loads,f)
def data(name,m):
    return np.fromfile(checked(name,m['files'][name]),dtype='<u2')
def rawsha(a):return hashlib.sha256(a.tobytes()).hexdigest()
manifest=BASE['manifest']
log('GPU',torch.cuda.get_device_name(),torch.cuda.device_count())
parent=checked('out/ckpt.pt',manifest['checkpoint'])
pilot=data('pilot.bin',PILOT)
assert len(pilot)==1642565+6203
idx=list(read(checked('index.jsonl',PILOT['files']['index.jsonl'])))
assert sum(r['length']+1 for r in idx)==len(pilot)
# Identical common records. Replace approximately 25% of tokens from procedural sources.
rng=random.Random(62201)
common=[];quota=0
for r in idx:
    s=r['offset']; n=r['length']+1
    assert pilot[s+n-1]==50256
    if r['source'] in 'DEFGI' and quota<len(pilot)//4 and rng.random()<.55:
        quota+=n
    else: common.append(pilot[s:s+n])
assert quota>=len(pilot)//5
held=[]
extra=[]
for k,w in zip('ABCDEFGH',[12,10,32,10,10,10,8,8]):
    a=data(k+'-train.bin',CUR)
    stops=np.flatnonzero(a==50256)+1
    assert len(stops)==CUR['stats'][k]['records']['train']
    need=math.ceil(quota*w/100)
    for j in range(len(stops)):
        s=0 if not j else stops[j-1]
        extra.append(a[s:stops[j]])
        if stops[j]>=need: break
    val=data(k+'-dev.bin',CUR)
    assert len(val)>=4097
    held.append(val[:4097])
rng.shuffle(extra)
combined=list(common)
for row in extra: combined.insert(rng.randrange(len(combined)+1),row)
modified=np.concatenate(combined)[:len(pilot)]
assert len(modified)==len(pilot)
evaldata=torch.tensor(np.array(held).astype('int64'),device=dev)
english=torch.tensor([[50256]+r['ids'] for r in read(checked('private-english.jsonl',manifest['english']))],device=dev)
assert english.shape==(500,97)
qs=list(read(checked('private-questions.jsonl',manifest['questions'])))
enc=tiktoken.get_encoding('gpt2')
questions=defaultdict(list)
for i,r in enumerate(qs):
    tokens=enc.encode_ordinary(r['prompt'])
    questions[len(tokens)].append((i,tokens))
assert len(qs)==2500
numbers=[enc.encode_ordinary(' '+str(i))[0] for i in range(100)]
ck=torch.load(parent,map_location='cpu',weights_only=False)
assert ck['step']==4801 and ck['tokens']==2517106688
cfg=ck['config']
original=ck['model']
del ck
net=GPT(GPTConfig(**cfg['model'])).to(dev)
assert sum(p.numel() for p in net.parameters())==147803904
net.load_state_dict(original,strict=True)
@torch.no_grad()
def evaluate():
    net.eval()
    def loss(a,bs):
        vals=[]
        for x in a.split(bs):
            logits=net(x[:,:-1])[0]
            vals.append(torch.nn.functional.cross_entropy(logits.flatten(0,1),x[:,1:].reshape(-1),reduction='none').reshape(len(x),-1).mean(1))
        return torch.cat(vals).double().cpu().numpy()
    eng=loss(english,12)
    held_loss=loss(evaldata[:,:4096].reshape(-1,512),4)
    assert np.isfinite(eng).all() and np.isfinite(held_loss).all()
    return dict(english=eng.mean(),foundation=held_loss.mean(),domains=held_loss.reshape(8,-1).mean(1).tolist())
@torch.no_grad()
def probe(label):
    net.eval()
    preds={}
    for group in questions.values():
        for j in range(0,len(group),32):
            batch=group[j:j+32]
            x=torch.tensor([s for i,s in batch],device=dev)
            logits=net(x)[0][:,-1].float().log_softmax(-1)
            assert torch.isfinite(logits).all()
            preferred=logits.argmax(-1).cpu().tolist()
            scores=logits[:,numbers].cpu().tolist()
            for (i,_),a,ll in zip(batch,preferred,scores):
                r=qs[i]; y=r['answer']
                best=max(r['choices'],key=lambda v:ll[v])
                preds[i]=[int(best==y),int(a==numbers[y]),-ll[y],best,a]
    assert len(preds)==2500
    ordered=[preds[i] for i in range(len(preds))]
    np.save(out/(label+'.npy'),np.array(ordered))
    return dict(rank=sum(p[0] for p in ordered),top1=sum(p[1] for p in ordered),nll=np.mean([p[2] for p in ordered]))
report=dict(source=manifest['checkpoint'],gpu=torch.cuda.get_device_name(),pytorch=str(torch.__version__),replacement=quota,
            data=[rawsha(pilot),rawsha(modified)],runs={})
def write():
    report['seconds']=time.monotonic()-start
    (out/'training.json').write_text(json.dumps(report,allow_nan=False,indent=2))
base=evaluate()
report.update(base=base,probe=probe('original'))
log('baseline',base,report['probe'])
assert abs(base['english']-BASE['english']['nll'])<.002
write()
def run(label,stream,lr):
    log('start',label,lr)
    net.load_state_dict(original,strict=True)
    torch.manual_seed(62201)
    np.random.seed(62201); random.seed(62201)
    opt=torch.optim.AdamW(net.parameters(),lr=lr,betas=(.9,.95),weight_decay=.1,fused=True)
    scheduler=torch.optim.lr_scheduler.LambdaLR(opt,lambda s:1.)
    scaler=torch.amp.GradScaler('cuda',init_scale=1024)
    seq=torch.tensor(np.r_[50256,stream].astype('int64'),device=dev)
    steps=len(stream)//8192
    ckpt=out/(label+'.pt')
    history=[]
    result=dict(lr=lr,steps=0,tokens=0,checks=history,status='running')
    report['runs'][label]=result
    def save(step):
        state=dict(config=cfg,model=net.state_dict(),optimizer=opt.state_dict(),scheduler=scheduler.state_dict(),scaler=scaler.state_dict(),
            rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state(),numpy=np.random.get_state(),python=random.getstate(),
            step=4801+step,tokens=2517106688+step*8192,cursor=step*8192,session_step=step,stream=rawsha(stream),
            source=manifest['checkpoint'],arm=label,seed=62201)
        tmpfile=ckpt.with_suffix('.tmp')
        torch.save(state,tmpfile)
        tmpfile.replace(ckpt)
    def verify(step):
        x=torch.load(ckpt,map_location='cpu',weights_only=False)
        assert x['cursor']==step*8192 and x['stream']==rawsha(stream)
        net.load_state_dict(x['model'],strict=True)
        opt.load_state_dict(x['optimizer'])
        scheduler.load_state_dict(x['scheduler'])
        scaler.load_state_dict(x['scaler'])
        torch.set_rng_state(x['rng']);torch.cuda.set_rng_state(x['cuda_rng'])
        random.setstate(x['python']);np.random.set_state(x['numpy'])
        assert all(torch.equal(p.detach().cpu(),x['model'][k]) for k,p in net.state_dict().items())
        for p,q in zip(opt.state_dict()['state'].values(),x['optimizer']['state'].values(),strict=True):
            assert all(torch.equal(p[n].cpu(),q[n]) for n in p)
        assert scheduler.last_epoch==step and torch.equal(torch.cuda.get_rng_state(),x['cuda_rng'])
    step=skips=0
    while step<steps:
        if time.monotonic()-start>3000:
            result['status']='time_limit'
            break
        net.train()
        batch=seq[step*8192:(step+1)*8192+1].unfold(0,1025,1024)
        assert batch.shape==(8,1025)
        opt.zero_grad(set_to_none=True)
        for part in batch.split(2):
            with torch.autocast('cuda',dtype=torch.float16):
                loss=net(part[:,:-1].contiguous(),part[:,1:].contiguous())[1]/4
            assert torch.isfinite(loss)
            scaler.scale(loss).backward()
        scaler.unscale_(opt)
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.)
        if not torch.isfinite(norm):
            scaler.update()
            skips+=1
            assert skips<10
            continue
        scaler.step(opt);scaler.update();scheduler.step()
        step+=1
        if step in [16,64,128,steps]:
            scores=evaluate()
            gap=scores['english']-base['english']
            history.append(dict(step=step,delta=gap,**scores))
            result.update(steps=step,tokens=step*8192,skips=skips)
            log(label,step,'delta',gap,'held',scores['foundation'])
            if gap>.03 or scores['foundation']>base['foundation'] or (len(history)>1 and scores['foundation']>history[-2]['foundation']+.005):
                result['status']='rollback'
                write()
                break
            save(step)
            if step==16:
                verify(step)
                result['reloaded']=True
            result['saved_step']=step
            write()
    if step==steps and result['status']=='running':
        result['status']='completed'
    if ckpt.exists():
        verify(result['saved_step'])
        result['sha256']=sha(ckpt)
        result['probe']=probe(label)
        result['saved_eval']=evaluate()
    if result['status']=='running':result['status']='stopped'
    log(label,result)
    write()
    net.zero_grad(set_to_none=True)
    return result['status']=='completed'
for lr,suffix in [(1e-5,'10'),(5e-6,'05')]:
    a=run('plain'+suffix,pilot,lr)
    gc.collect();torch.cuda.empty_cache()
    b=run('curriculum'+suffix,modified,lr)
    gc.collect();torch.cuda.empty_cache()
    if (a and b) or time.monotonic()-start>2500:break
report['finished']=True
write()
log('done')
