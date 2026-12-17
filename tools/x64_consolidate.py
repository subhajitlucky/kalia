"""Private Kaggle CPU development screen. Package from the repository root."""
import hashlib
import json
import math
from pathlib import Path
import random

SOURCES = {
    "base": ("kalia-x64-v150-full5", "out/ckpt.pt", "29f67da88e66157c1d6910741876e82a071391e22ec3f123d4a6a39b7091e6d3"),
    "chat": ("kalia-sft-train", "sftout/ckpt.pt", "8fed0e66fbe2cf9fae57c8a31dffbbf65fdee498efcb44edea6b475b95c32f4c"),
    "math": ("kalia-n4-train-b", "n4out/ckpt.pt", "b9f6dff3c3cbce534cfb54f8c3fc04b41aadd08914471d1841934f681a03ecf5"),
    "equation": ("kalia-n4-equation-retrain", "equation-specialist.pt", "91066de20d73a55ecbe330cebfd50c93b31ac486d9aa89641dfd46fa1127d2ad"),
}
ARMS = dict(base=(0,0,0), conservative=(.125,.125,.0625),
            balanced=(.25,.25,.125), math_focus=(.25,.50,.25))


def select(results):
    b = results["base"]
    candidates = []
    for name in ARMS:
        m = results[name]
        if not all(math.isfinite(m[k]) for k in ("wiki","qa","arithmetic","groups")):
            raise ValueError("nonfinite score")
        gains = [b[k]-m[k] for k in ("qa","arithmetic")]
        if (m["wiki"]<=b["wiki"]+.03 and min(gains)>=-.05 and max(gains)>=.10
                and m["groups"]>=b["groups"]):
            candidates.append(name)
    return min(candidates,key=lambda n:(results[n]["qa"]+results[n]["arithmetic"],
                                        results[n]["wiki"]),default="base")


def blend(b,c,m,e,coeff):
    a,d,f = coeff
    return b+a*(c-b)+d*(m-b)+f*(e-m)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def main():
    import torch
    import tiktoken
    import pyarrow.parquet as pq
    from model import GPT,GPTConfig
    from tools.train_150m_wide_session import download,SHARDS
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    out = Path("/kaggle/working")
    states = {}
    for label,(slug,suffix,digest) in SOURCES.items():
        path, = [p for p in Path("/kaggle/input").rglob(Path(suffix).name)
                 if slug in p.parts and p.as_posix().endswith("/"+suffix)]
        if sha(path)!=digest:
            raise ValueError("checkpoint mismatch "+label)
        ck = torch.load(path,map_location="cpu",weights_only=False)
        if label=="base":
            assert ck["step"]==4801 and ck["tokens"]==2517106688
            config=ck["config"]["model"]
            net=GPT(GPTConfig(**config)).eval()
            assert sum(p.numel() for p in net.parameters())==147803904
        assert GPTConfig(**ck["config"]["model"])==net.cfg
        weights=ck["model"]
        net.load_state_dict(weights,strict=True)
        assert torch.equal(weights["tok_emb.weight"],weights["lm_head.weight"])
        assert all(v.dtype==torch.float32 and torch.isfinite(v).all() for v in weights.values())
        states[label]=weights
        del ck
        print("verified",label,digest,flush=True)
    b,c,m,e=[states[k] for k in SOURCES]
    changed=[k for k in m if not torch.equal(m[k],e[k])]
    assert set(changed)=={"blocks.37.attn.qkv.weight","blocks.37.attn.proj.weight"}
    enc=tiktoken.get_encoding("gpt2").encode_ordinary
    name="validation-00000-of-00001"
    download(name,SHARDS[name],Path("wiki.parquet"))
    text="".join(pq.read_table("wiki.parquet",columns=["text"])["text"].to_pylist())
    ids=enc(text)
    wiki=[([],ids[i:i+129]) for i in [(len(ids)-129)*j//19 for j in range(20)]]
    data=json.loads(Path("tasks.json").read_text())
    qa=[(enc("User: "+q+"\nAssistant:"),enc(" "+a)) for q,a in data["qa"]]
    rng=random.Random(1414)
    arithmetic=[]
    for i in range(64):
        x,y=rng.randint(21,80),rng.randint(2,19)
        op,value=("+",x+y) if i%2 else ("-",x-y)
        arithmetic.append((enc(f"{x} {op} {y} ="),enc(" "+str(value))))
    signs=[(enc(p),[enc(" +")[0] if plus else enc(" -")[0]]) for p,plus in data["signs"]]
    ops=[enc(" -")[0],enc(" +")[0]]

    def score(rows,sign=False):
        scores=[]
        for start in range(0,len(rows),8):
            batch=rows[start:start+8]
            tokens=torch.nn.utils.rnn.pad_sequence([torch.tensor(p+a) for p,a in batch],batch_first=True)
            logits=net(tokens[:,:-1])[0]
            for j,(p,a) in enumerate(batch):
                if sign:
                    scores.append(int(ops[logits[j,len(p)-1,ops].argmax().item()]==a[0]))
                else:
                    lo,hi=max(0,len(p)-1),len(p)+len(a)-1
                    scores.append(torch.nn.functional.cross_entropy(logits[j,lo:hi],tokens[j,lo+1:hi+1]).item())
        return scores

    def apply(label):
        if label=="base":
            net.load_state_dict(b)
        else:
            net.load_state_dict({k:blend(b[k],c[k],m[k],e[k],ARMS[label]) for k in b})
        assert all(torch.isfinite(p).all() for p in net.parameters())

    report=dict(sources=SOURCES,arms=ARMS,changed=changed,results={},rows={},
                tasks_sha=sha(Path("tasks.json")),wiki_sha=SHARDS[name])
    for label in ARMS:
        apply(label)
        rows={k:score(v) for k,v in [("wiki",wiki),("qa",qa),("arithmetic",arithmetic)]}
        metrics={k:sum(v)/len(v) for k,v in rows.items()}
        hits=score(signs,True)
        metrics.update(groups=sum(all(hits[i:i+4]) for i in range(0,80,4)),signs=sum(hits))
        report["results"][label]=metrics
        report["rows"][label]=dict(rows,signs=hits)
        print(label,metrics,flush=True)
    winner=select(report["results"])
    report["winner"]=winner
    if winner!="base":
        apply(winner)
        path=out/"x64-merged.pt"
        torch.save(dict(model=net.state_dict(),config={"model":config},sources=SOURCES,
                        coefficients=ARMS[winner]),path)
        reloaded=torch.load(path,map_location="cpu",weights_only=True)
        assert all(torch.equal(v,reloaded["model"][k]) for k,v in net.state_dict().items())
        report["sha256"]=sha(path)
    (out/"screen.json").write_text(json.dumps(report,indent=2))
    print("selected",winner,flush=True)


if __name__=="__main__":
    main()
