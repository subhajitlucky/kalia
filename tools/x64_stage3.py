"""Private Kaggle-only X64 architecture screen."""
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import torch
from model import GPT,GPTConfig
from tools.x64_architecture import Retrofit
from tools.x64_decision import decide
from tools.foundation_eval import CHECKPOINTS, input_path, ktok, ACAD

OUT=Path("/kaggle/working")
DEVICE="cuda" if torch.cuda.is_available() else "cpu"
TRAIN="812c241f93196b48e6612cbaf43deb290554878529c07bf3a78fe5004fd91e00"


def dataset():
    import tiktoken
    import pyarrow.parquet as pq
    from tools.train_150m_wide_session import download,SHARDS
    tok=ktok()
    gpt=tiktoken.get_encoding("gpt2")
    def transcode(row):
        text=tok.decode(row.tolist(),skip_special_tokens=False)
        clean=text.split("\ufffd")[0]
        ids=gpt.encode_ordinary(clean)
        assert gpt.decode(ids)==clean
        return ids
    src="kalia-wide-academic-v1"
    train=np.fromfile(input_path(src,"academic.bin",TRAIN),dtype="<u2")
    dev=np.fromfile(input_path(src,"academic-dev.bin",ACAD),dtype="<u2").reshape(256,257)
    docs=np.split(train,np.flatnonzero(train==0)+1)[:-1]
    assert len(docs)==15805
    # Use complete source documents with a genuine GPT-2 EOS as a boundary.
    rows=[]
    for idx in np.random.default_rng(741).permutation(len(docs)):
        ids=transcode(docs[idx][:-1])
        if len(ids)>=256:
            rows.append([gpt.eot_token]+ids[:256])
        if len(rows)==1536:
            break
    assert len(rows)==1536
    val=[[gpt.eot_token]+transcode(d)[:128] for d in dev]
    assert all(len(v)==129 for v in val)
    name="validation-00000-of-00001"
    download(name,SHARDS[name],Path("wiki.parquet"))
    wiki=gpt.encode_ordinary("".join(pq.read_table("wiki.parquet")["text"].to_pylist()))
    samples=[wiki[i:i+129] for i in np.linspace(0,len(wiki)-129,64,dtype=int)]
    return [torch.tensor(x,device=DEVICE) for x in (rows,val,samples)]


def sync():
    if DEVICE=="cuda":
        torch.cuda.synchronize()


def loss(net,x):
    scores=net(x[:,:-1])
    return torch.nn.functional.cross_entropy(scores.flatten(0,1),x[:,1:].reshape(-1),
                                              reduction="none").view(len(x),-1).mean(1)


@torch.no_grad()
def evaluate(net,dev,wiki):
    return {name:torch.cat([loss(net,x) for x in rows.split(4)]).tolist()
            for name,rows in [("academic",dev),("wiki",wiki)]}


@torch.no_grad()
def safety(net,x):
    changed=x.clone()
    changed[:,64:]=50256
    torch.testing.assert_close(net(x)[:,:64],net(changed)[:,:64],rtol=1e-5,atol=1e-5)


def run(core,arm,seed,data,budget=None):
    torch.manual_seed(seed)
    train,dev,wiki=data
    phase=seed-1415
    dev=dev[phase*128:(phase+1)*128]
    wiki=wiki[phase*32:(phase+1)*32]
    order=np.random.default_rng(seed).permutation(512 if phase==0 else 1024)+512*phase
    net=Retrofit(core,arm).to(DEVICE).eval()
    extra=net.delta()
    assert not any(p.requires_grad for p in core.parameters())
    x=dev[:2,:128]
    with torch.no_grad():
        torch.testing.assert_close(net(x),core(x)[0],rtol=0,atol=0)
    net.enabled=False
    before=evaluate(net,dev,wiki)
    net.enabled=True
    opt=torch.optim.AdamW(extra.values(),lr=.001,betas=(.9,.95),weight_decay=0.)
    print("start",arm,seed,"off",np.mean(before["academic"]),flush=True)
    sync()
    start=time.monotonic()
    for step,idx in enumerate(order.reshape(-1,4),1):
        opt.zero_grad(set_to_none=True)
        batch=train[idx.tolist()]
        loss(net,batch).mean().backward()
        norm=torch.nn.utils.clip_grad_norm_(list(extra.values()),1.,error_if_nonfinite=True)
        opt.step()
        sync()
        elapsed=time.monotonic()-start
        if step%32==0:
            print(arm,seed,step,round(elapsed,2),float(norm),flush=True)
        if budget is not None and elapsed>=budget:
            break
    assert all(p.grad is None for p in core.parameters())
    assert all(torch.isfinite(p).all() for p in extra.values())
    safety(net,x)
    after=evaluate(net,dev,wiki)
    timings={True:[],False:[]}
    with torch.no_grad():
        for repeat in range(6):
            for enabled in ((False,True) if repeat%2 else (True,False)):
                net.enabled=enabled
                sync()
                t=time.monotonic()
                for _ in range(3):
                    net(dev[:4,:128])
                sync()
                if repeat:
                    timings[enabled].append((time.monotonic()-t)*1000/3)
    net.enabled=True
    report=dict(arm=arm,seed=seed,steps=step,tokens=step*1024,trainable=sum(p.numel() for p in extra.values()),
                seconds=elapsed,budget=budget,off=before,on=after,off_ms=timings[False],on_ms=timings[True],
                order_sha=hashlib.sha256(order[:step*4].tobytes()).hexdigest(),parent=CHECKPOINTS["original"][2],
                training_sha=TRAIN,dev_sha=ACAD,device=torch.cuda.get_device_name() if DEVICE=="cuda" else DEVICE,
                torch=str(torch.__version__))
    report["decision"]=decide(report)
    if arm=="loop":
        report["mean_abs_gate"]=float(net.gate.detach().tanh().abs().mean())
    path=OUT/f"{arm}-{seed}.pt"
    torch.save(dict(parent=report["parent"],arm=arm,seed=seed,extra={k:v.detach().cpu() for k,v in extra.items()}),path)
    check=torch.load(path,map_location="cpu",weights_only=True)
    assert all(torch.equal(check["extra"][k],v.detach().cpu()) for k,v in extra.items())
    report["delta_sha"]=hashlib.sha256(path.read_bytes()).hexdigest()
    (OUT/f"{arm}-{seed}.json").write_text(json.dumps(report,indent=2,allow_nan=False))
    print("result",arm,seed,report["decision"],flush=True)
    return report


def main():
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    ck=torch.load(input_path(*CHECKPOINTS["original"]),map_location="cpu",weights_only=False)
    assert ck["step"]==4801 and ck["tokens"]==2517106688
    core=GPT(GPTConfig(**ck["config"]["model"]))
    core.load_state_dict(ck["model"],strict=True)
    original={k:v.cpu().clone() for k,v in core.state_dict().items()}
    del ck
    core.requires_grad_(False).eval().to(DEVICE)
    print("X64 verified",DEVICE,flush=True)
    data=dataset()
    first=[run(core,arm,1415,data) for arm in ("loop","memory")]
    budget=min(r["seconds"] for r in first)
    for r in first:
        if r["decision"]["passed"]:
            run(core,r["arm"],1416,data,budget)
    assert all(torch.equal(p.cpu(),original[k]) for k,p in core.state_dict().items())
    print("X64 unchanged",flush=True)
    (OUT/"integrity.json").write_text(json.dumps(dict(unchanged=True,source=CHECKPOINTS["original"][2],
                                                    params=sum(p.numel() for p in core.parameters()))))


if __name__=="__main__":
    main()
