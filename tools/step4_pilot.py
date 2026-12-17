"""Private sequential Kaggle pilots. All arms reset to pinned, original X64."""
import json
import time
import gc
import numpy as np
import torch
from torch import nn
from tools.foundation_eval import CHECKPOINTS, input_path, OUT
from tools.x64_stage3 import DEVICE, sync, loss, safety
from tools.x64_architecture import Retrofit
from tools.step4_design import CONFIRM, RATES, DIGEST, SEEDS, order, parse, questions
from model import GPT, GPTConfig
from optim import split_muon_params, MuonWithAuxAdam
from pathlib import Path
import hashlib

class SinglePass(nn.Module):
    """Learn a channel scale at the same depth and cost in weights as recurrence."""
    def __init__(self,core):
        super().__init__()
        self.core=core.requires_grad_(False)
        self.gate=nn.Parameter(torch.zeros(512))

    def forward(self,x):
        m=self.core
        h=m.tok_emb(x)
        for i,block in enumerate(m.blocks):
            h=block(h)
            if i==27:
                h=h*(1+self.gate.tanh())
        return m._finish(m.lm_head(m.norm_f(h)),None,None)[0]


class Plain(nn.Module):
    def __init__(self,core):
        super().__init__()
        self.core=core

    def forward(self,x):
        return self.core(x)[0]


@torch.no_grad()
def evaluate(net,sets):
    values={}
    for name,rows in sets.items():
        y=torch.cat([loss(net,b) for b in rows.split(4)])
        assert y.isfinite().all()
        values[name]=y.tolist()
    return values


@torch.no_grad()
def generate(net):
    import tiktoken
    enc=tiktoken.get_encoding("gpt2")
    rows=questions()
    # Teacher-force only remaining prompt tokens. Each generated position is causal.
    prompts=[enc.encode_ordinary(r["prompt"]) for r in rows]
    for offset in range(0,len(rows),8):
        p=prompts[offset:offset+8]
        tokens=torch.full((len(p),max(map(len,p))+48),enc.eot_token,device=DEVICE,dtype=torch.long)
        for i,x in enumerate(p):
            tokens[i,:len(x)]=torch.tensor(x,device=DEVICE)
        for pos in range(min(map(len,p)),tokens.shape[1]):
            y=net(tokens[:,:pos])[:,-1].argmax(-1)
            for i,x in enumerate(p):
                if len(x)<=pos:
                    tokens[i,pos]=y[i]
        for j,x in enumerate(p):
            ids=tokens[j,len(x):len(x)+48].tolist()
            raw=enc.decode(ids[:ids.index(enc.eot_token)] if enc.eot_token in ids else ids)
            raw=raw.split("\nQ:")[0].split("\nUser:")[0]
            rows[offset+j].update(raw=raw,answer=parse(raw))
    return rows


def optimizer(core,mode):
    if mode=="muon":
        hidden,other=split_muon_params(core)
        return MuonWithAuxAdam(hidden,other,muon_lr=.001,muon_weight_decay=.1,adam_lr=3e-5)
    return torch.optim.AdamW(core.parameters(),lr=RATES[mode],betas=(.9,.95),weight_decay=.1)


def train(net,opt,rows,checkpoints,cal,final,control):
    trace=[]
    elapsed=0.
    params=[p for p in net.parameters() if p.requires_grad]
    assert sum(p.numel() for p in params)==(512 if control else 147803904)
    for step,batch in enumerate(rows,1):
        sync()
        t=time.perf_counter()
        opt.zero_grad(set_to_none=True)
        y=loss(net,batch).mean()
        y.backward()
        torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        sync()
        elapsed+=time.perf_counter()-t
        if step in checkpoints:
            trace.append(dict(step=step,seconds=elapsed,cal=evaluate(net,cal)))
    return dict(trace=trace,final=evaluate(net,final),trainable=sum(p.numel() for p in params))


def main(confirm=False):
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    assert hashlib.sha256(Path("rows.npz").read_bytes()).hexdigest()==DIGEST
    with np.load("rows.npz") as archive:
        data={k:torch.tensor(archive[k].astype(np.int64),device=DEVICE) for k in archive.files}
    if confirm:
        assert hashlib.sha256(Path("confirm.npz").read_bytes()).hexdigest()==CONFIRM
        with np.load("confirm.npz") as fresh:
            assert set(fresh.files)=={"manual_held","research_held","wiki","prior"}
            data.update({k:torch.tensor(fresh[k].astype(np.int64),device=DEVICE) for k in fresh.files})
    cal={k:data[k+"_held"][:32] for k in ("manual","research")}
    final={k:data[k+"_held"][32:] for k in ("manual","research")}
    final["wiki"]=data["wiki"]
    if confirm:
        final["prior"]=data["prior"]
    ck=torch.load(input_path(*CHECKPOINTS["original"]),map_location="cpu",weights_only=False)
    assert ck["tokens"]==2517106688 and ck["step"]==4801
    core=GPT(GPTConfig(**ck["config"]["model"])).eval().to(DEVICE)
    original=ck["model"]
    del ck
    core.load_state_dict(original,strict=True)
    report=dict(source=CHECKPOINTS["original"][2],data=DIGEST,torch=str(torch.__version__),
                device=torch.cuda.get_device_name() if DEVICE=="cuda" else DEVICE,
                base=dict(cal=evaluate(Plain(core),cal),final=evaluate(Plain(core),final)),runs={})
    if confirm:
        report.update(confirmation=CONFIRM,rates=RATES)
    def save():
        (OUT/("confirm.json" if confirm else "pilot.json")).write_text(json.dumps(report,allow_nan=False))
    print("verified",report["device"],flush=True)
    def batches(seed,recipe):
        return [torch.stack([data[k][j] for k,j in b]) for b in order(seed,recipe)]
    grid=[("manual","adam"),("research","muon"),("research","adam"),("manual","muon")]
    if confirm:
        grid=[("research",mode) for mode in RATES]
    for seed in SEEDS:
        for recipe,mode in grid if seed==SEEDS[0] else reversed(grid):
            core.load_state_dict(original,strict=True)
            core.requires_grad_(True)
            torch.manual_seed(seed)
            name=f"{seed}-{recipe}-{mode}"
            result=train(Plain(core),optimizer(core,mode),batches(seed,recipe),(8,16,24,32),cal,final,False)
            if confirm:
                result["answers"]=generate(Plain(core))
            report["runs"][name]=result
            print(name,round(result["trace"][-1]["seconds"],2),flush=True)
            save()
            core.zero_grad(set_to_none=True)
            gc.collect()
    core.load_state_dict(original,strict=True)
    if confirm:
        assert all(torch.equal(p.cpu(),original[k]) for k,p in core.state_dict().items())
        report["restored"]=True
        save()
        return
    core.requires_grad_(False)
    for seed in SEEDS:
        for mode in (("scale","loop") if seed==SEEDS[0] else ("loop","scale")):
            net=(SinglePass(core) if mode=="scale" else Retrofit(core,"loop")).to(DEVICE).eval()
            x=cal["manual"][:2,:64]
            with torch.no_grad():
                torch.testing.assert_close(net(x),core(x)[0],rtol=0,atol=0)
            opt=torch.optim.AdamW([net.gate],lr=.001,betas=(.9,.95),weight_decay=0.)
            result=train(net,opt,batches(seed,"control"),(32,),cal,final,True)
            safety(net,x)
            result["gate"]=net.gate.detach().cpu().tolist()
            name=f"{seed}-control-{mode}"
            report["runs"][name]=result
            print(name,round(result["trace"][-1]["seconds"],2),flush=True)
            save()
    for mode in ("base","scale","loop"):
        net={"base":lambda:Plain(core),"scale":lambda:SinglePass(core),"loop":lambda:Retrofit(core,"loop")}[mode]().to(DEVICE).eval()
        if mode!="base":
            with torch.no_grad():
                net.gate.copy_(torch.tensor(report["runs"][f"{SEEDS[0]}-control-{mode}"]["gate"]))
        target=report["base"] if mode=="base" else report["runs"][f"{SEEDS[0]}-control-{mode}"]
        target["answers"]=generate(net)
        print("generated",mode,flush=True)
        save()
    assert all(torch.equal(p.cpu(),original[k]) for k,p in core.state_dict().items())
    report["restored"]=True
    save()


if __name__=="__main__":
    import sys
    main("--confirm" in sys.argv)
