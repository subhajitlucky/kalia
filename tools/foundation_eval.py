"""Kaggle-only matched inference. One fresh subprocess per checkpoint."""
import hashlib
import json
import os
from pathlib import Path
import resource
import subprocess
import sys
import time

import numpy as np

from tools.foundation_tasks import probes, correct

CHECKPOINTS = {
    "original": ("kalia-x64-v150-full5","out/ckpt.pt","29f67da88e66157c1d6910741876e82a071391e22ec3f123d4a6a39b7091e6d3"),
    "consolidated": ("kalia-x64-consolidate","x64-merged.pt","b9a5a8b628ad78ddd6186878430c76a4ee520434b452559a9123c2dc7d515213"),
    "wide": ("kalia-wide-merge-pair","merged.pt","e907cfe52929bfce644c3dcb032b00e211dbe38d0ccb649627ce11c950d467f8"),
}
ACAD = "a7897c80cce072a1a21e38a066a3039ebc3dbc343f51c66a95ecb4f50066e8e4"
WIKI = "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91"
TOK = "0b909069ec48d67678b7bf015bf8c58818de9f94ce59d54705b2372f1cdb9a5b"
OUT = Path("/kaggle/working")


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def input_path(slug, name, sha):
    p, = [p for p in Path("/kaggle/input").rglob(Path(name).name)
          if slug in p.parts and p.as_posix().endswith("/"+name)]
    with p.open("rb") as f:
        assert hashlib.file_digest(f,"sha256").hexdigest()==sha
    return p


def ktok():
    from tokenizers import Tokenizer
    path=Path("docs/results/ktok-v0/ktok_32k.json")
    assert hashlib.sha256(path.read_bytes()).hexdigest()==TOK
    return Tokenizer.from_file(str(path))


def prepare():
    import pyarrow.parquet as pq
    from tools.train_150m_wide_session import download
    download("test-00000-of-00001", WIKI, Path("test.parquet"))
    lines=pq.read_table("test.parquet",columns=["text"])["text"].to_pylist()
    paragraphs=[x.strip() for x in lines if len(x.strip())>=520]
    tok=ktok()
    data=np.fromfile(input_path("kalia-wide-academic-v1","academic-dev.bin",ACAD),dtype="<u2").reshape(256,257)
    texts={"wiki":[paragraphs[i] for i in np.linspace(0,len(paragraphs)-1,128,dtype=int)],
           "academic":[tok.decode(row.tolist()) for row in data[128:]]}
    for key,items in texts.items():
        items=[s[:512].rsplit(" ",1)[0] for s in items]
        assert len(set(items))==128 and all(len(s)>250 and "\ufffd" not in s for s in items)
        texts[key]=items
    Path("texts.json").write_text(json.dumps(texts))


def run(arm):
    import torch
    import tiktoken
    from model import GPT,GPTConfig
    from kv_cache import KVCache

    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    device="cuda" if torch.cuda.is_available() else "cpu"
    if arm=="wide":
        tok=ktok()
        encode=lambda s:tok.encode(s).ids
        decode=lambda ids:tok.decode(ids,skip_special_tokens=False)
        eos=0
    else:
        tok=tiktoken.get_encoding("gpt2")
        encode,decode,eos=tok.encode_ordinary,tok.decode,tok.eot_token
    ck=torch.load(input_path(*CHECKPOINTS[arm]),map_location="cpu",weights_only=False)
    cfg=GPTConfig(**ck["config"]["model"])
    net=GPT(cfg).eval()
    net.load_state_dict(ck["model"],strict=True)
    del ck
    net=net.to(device)
    assert net.supports_kv_cache()
    if device=="cuda":
        torch.cuda.reset_peak_memory_stats()

    def sync():
        if device=="cuda":
            torch.cuda.synchronize()

    def cache(n,length):
        return KVCache(cfg.n_layer,n,cfg.n_kv_head or cfg.n_head,cfg.n_embd//cfg.n_head,
                       length,device=device)

    texts=json.loads(Path("texts.json").read_text())
    report=dict(arm=arm,sha=CHECKPOINTS[arm][2],torch=str(torch.__version__),
                device=torch.cuda.get_device_name() if device=="cuda" else "cpu",
                params=sum(p.numel() for p in net.parameters()),texts={},answers=[])
    # Each document begins after exactly one model-specific EOS context token.
    # Score every document byte, excluding the artificial prefix and any terminal EOS.
    warm=torch.tensor([[eos]+encode(texts["wiki"][0])[:63]],device=device)
    net(warm)
    sync()
    for domain,corpus in texts.items():
        encoded=[encode(s) for s in corpus]
        assert all(decode(ids)==s and eos not in ids for s,ids in zip(corpus,encoded))
        scores=[]
        sync()
        t=time.perf_counter()
        for i in range(0,len(corpus),8):
            chunk=encoded[i:i+8]
            ids=torch.nn.utils.rnn.pad_sequence([torch.tensor([eos]+r) for r in chunk],batch_first=True).to(device)
            logits=net(ids[:,:-1])[0]
            losses=torch.nn.functional.cross_entropy(logits.transpose(1,2),ids[:,1:],reduction="none")
            sums=[losses[j,:len(r)].double().sum() for j,r in enumerate(chunk)]
            scores.extend(torch.stack(sums).tolist())
            del logits,losses
        sync()
        elapsed=time.perf_counter()-t
        assert np.isfinite(scores).all()
        report["texts"][domain]=[dict(key=digest(s),bytes=len(s.encode()),tokens=len(r),bits=v/np.log(2))
                                 for s,r,v in zip(corpus,encoded,scores)]
        report[domain+"_seconds"]=elapsed
        print(arm,domain,sum(scores)/np.log(2)/sum(len(s.encode()) for s in corpus),flush=True)
    groups={}
    for i,row in enumerate(probes()):
        seq=encode(row["prompt"])
        assert decode(seq)==row["prompt"]
        groups.setdefault(len(seq),[]).append((i,seq,row))
    for length,group in groups.items():
        for start in range(0,len(group),16):
            batch=group[start:start+16]
            x=torch.tensor([r[1] for r in batch],device=device)
            buf=cache(len(batch),length+12)
            output=[]
            for step in range(12):
                y=net.forward_with_cache(x,buf)[:,-1].argmax(-1)
                if start==0 and step in (0,1) and length==next(iter(groups)):
                    check=torch.tensor([r[1] for r in batch],device=device)
                    if output:
                        check=torch.cat([check,output[0][:,None]],1)
                    assert torch.equal(net(check)[0][:,-1].argmax(-1),y)
                output.append(y)
                x=y[:,None]
            for (i,_,row),ids in zip(batch,torch.stack(output,1).tolist()):
                raw=decode(ids[:ids.index(eos)] if eos in ids else ids)
                report["answers"].append(dict(index=i,raw=raw,ok=correct(raw,row["gold"]),**row))
    report["answers"].sort(key=lambda r:r["index"])
    # Fixed-shape inference cost, independent of prompt length and generation early exits.
    times=[]
    for _ in range(4):
        x=warm.expand(4,-1).contiguous()
        buf=cache(4,80)
        sync()
        t=time.perf_counter()
        for _ in range(16):
            x=net.forward_with_cache(x,buf)[:,-1].argmax(-1,keepdim=True)
        sync()
        times.append(time.perf_counter()-t)
    report.update(seconds=times[1:],peak_cuda=torch.cuda.max_memory_allocated() if device=="cuda" else None,
                  peak_rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    (OUT/(arm+".json")).write_text(json.dumps(report,allow_nan=False))
    print(arm,"done",sum(r["ok"] for r in report["answers"]),flush=True)


if __name__=="__main__":
    if len(sys.argv)>1:
        run(sys.argv[1])
    else:
        prepare()
        for arm in CHECKPOINTS:
            subprocess.run([sys.executable,"-m","tools.foundation_eval",arm],check=True)
