"""One frozen backbone, train only the new module. Evaluate on versus off."""
import json
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch import nn
from model import GPT, GPTConfig
from tools.wide_corpus import TOKENIZER, sha

PARENT = "92e419a249c26758a841baef6356ee49008bdfb9dea4f6ee5a7ef8ba1906606f"
OUT = Path("/kaggle/working")
STEPS, LENGTH, SEED = 128, 1024, 1413


def source(name):
    path, = Path("/kaggle/input").rglob(name)
    return path


class Candidate(nn.Module):
    """Experimental forward only. No cached decoding or extra passes by default."""
    def __init__(self, core, arm):
        super().__init__()
        self.core = core
        self.arm = arm
        assert arm in ("base", "loop", "memory")
        if arm == "loop":
            self.gate = nn.Parameter(torch.zeros(core.cfg.n_embd))
        if arm == "memory":
            self.table = nn.Embedding(131072, 64)
            self.read = nn.Linear(64,core.cfg.n_embd,bias=False)
            nn.init.zeros_(self.read.weight)

    def forward(self, ids):
        core = self.core
        h = core.tok_emb(ids)
        if self.arm == "memory":
            # Only current and previous tokens enter the hashed bigram index.
            prev = nn.functional.pad(ids[:,:-1], (1,0))
            key = ((prev * 32003) ^ ids) % self.table.num_embeddings
            h = h + self.read(self.table(key)) * (ids != 0).unsqueeze(-1)
        for i, block in enumerate(core.blocks):
            h = block(h)
            if i == 17 and self.arm == "loop":
                repeat = h
                for j in range(6,18):
                    repeat = core.blocks[j](repeat)
                h = h + self.gate.tanh() * (repeat-h)
        return core.lm_head(core.norm_f(h))


def loss(net, data):
    x = torch.from_numpy(data.astype(np.int64)).cuda()
    with torch.autocast("cuda",dtype=torch.float16):
        logits = net(x[:,:-1])
        return nn.functional.cross_entropy(logits.flatten(0,1),x[:,1:].reshape(-1),
                                           reduction="none").view(len(x),-1).mean(1)


@torch.no_grad()
def evaluate(net, dev, wiki):
    net.eval()
    result = {}
    for name, matrix, batch in [("edu",dev,4),("wiki",wiki,2)]:
        scores = torch.cat([loss(net,matrix[i:i+batch]) for i in range(0,len(matrix),batch)])
        if not scores.isfinite().all():
            raise ValueError("nonfinite validation loss")
        result[name] = scores.tolist()
    net.train()
    return result


def checkpoint():
    manifest = json.loads(Path("active.json").read_text())
    path = source(manifest["file"])
    assert sha(path)==manifest["sha256"]
    return path,manifest


def worker(arm):
    torch.manual_seed(SEED)
    path,manifest = checkpoint()
    ck = torch.load(path,map_location="cpu",weights_only=True)
    config = ck["config"]["model"]
    assert ck.get("pretrain_tokens",ck.get("tokens")) == 256704512 and config["n_layer"] == 24
    core = GPT(GPTConfig(**config))
    core.load_state_dict(ck["model"])
    del ck
    core.requires_grad_(False)
    net = Candidate(core,arm).cuda()
    dev = np.fromfile(source("academic-dev.bin"),dtype="<u2").reshape(256,257)[128:]
    wiki = np.load("wiki.npy")
    train = np.memmap(source("academic.bin"),dtype="<u2",mode="r")
    starts = np.random.default_rng(SEED).permutation((len(train)-1)//LENGTH)[:STEPS*8]*LENGTH
    assert len(starts)==STEPS*8
    with torch.no_grad(), torch.autocast("cuda",dtype=torch.float16):
        ids = torch.tensor(dev[:2,:128].astype(np.int64),device="cuda")
        reference = core(ids)[0]
        torch.testing.assert_close(net(ids),reference,rtol=0,atol=0)
    net.arm = "base"
    torch.cuda.synchronize()
    t0 = time.monotonic()
    initial = evaluate(net,dev,wiki)
    torch.cuda.synchronize()
    base_time = time.monotonic()-t0
    net.arm = arm
    assert abs(np.mean(initial["wiki"])-manifest["wiki"])<.01
    print(arm,"initial",np.mean(initial["edu"]),np.mean(initial["wiki"]),flush=True)
    params = []
    extra = [p for name,p in net.named_parameters() if not name.startswith("core.")]
    if extra:
        params.append({"params":extra,"lr":.001,"weight_decay":0.})
    opt = torch.optim.AdamW(params,betas=(.9,.95),weight_decay=.1,fused=True)
    scale = torch.amp.GradScaler("cuda",init_scale=128)
    trace = []
    torch.cuda.synchronize()
    start = time.monotonic()
    for step, indices in enumerate(starts.reshape(-1,8),1):
        opt.zero_grad(set_to_none=True)
        for offsets in indices.reshape(4,2):
            rows = np.stack([train[i:i+LENGTH+1] for i in offsets])
            scale.scale(loss(net,rows).mean()/4).backward()
        scale.unscale_(opt)
        norm = torch.nn.utils.clip_grad_norm_(extra,1.,error_if_nonfinite=True)
        scale.step(opt)
        scale.update()
        if step%16==0:
            torch.cuda.synchronize()
            trace.append([step,time.monotonic()-start,float(norm)])
            print(arm,trace[-1],flush=True)
    t0 = time.monotonic()
    final = evaluate(net,dev,wiki)
    torch.cuda.synchronize()
    trial_time = time.monotonic()-t0
    with torch.no_grad(), torch.autocast("cuda",dtype=torch.float16):
        altered = ids.clone()
        altered[:,64:] = 0
        torch.testing.assert_close(net(ids)[:,:64],net(altered)[:,:64],rtol=0,atol=0)
    report = dict(arm=arm, parent=manifest["sha256"], corpus=json.loads(source("academic.json").read_text()),
                  parameters=sum(p.numel() for p in net.parameters()), gpu=torch.cuda.get_device_name(),
                  seed=SEED, starts=starts.tolist(), tokens=len(starts)*LENGTH, trace=trace,
                  initial=initial, final=final, peak_bytes=torch.cuda.max_memory_allocated())
    report.update(base_time=base_time, trial_time=trial_time, trainable=sum(p.numel() for p in extra))
    if arm=="loop":
        report["mean_abs_gate"] = net.gate.detach().tanh().abs().mean().item()
    torch.save(dict(config=config,arm=arm,parent=manifest["sha256"],
                    extra={k:v for k,v in net.state_dict().items() if not k.startswith("core.")},
                    module_tokens=report["tokens"]),OUT/(arm+".pt"))
    (OUT/(arm+".json")).write_text(json.dumps(report))
    print(arm,"final",np.mean(final["edu"]),np.mean(final["wiki"]),flush=True)


def main(arm):
    from tools.train_150m_wide_session import download, SHARDS
    from tokenizers import Tokenizer
    import pyarrow.parquet as pq
    assert torch.cuda.device_count()==2
    meta = json.loads(source("academic.json").read_text())
    assert meta["policy"]=="academic-ccby-v1" and meta["tokens"]>1048576 and meta["dev_groups"]==256 and meta["tokenizer"]==TOKENIZER
    assert meta["train_sha"]=="812c241f93196b48e6612cbaf43deb290554878529c07bf3a78fe5004fd91e00"
    assert meta["dev_sha"]=="a7897c80cce072a1a21e38a066a3039ebc3dbc343f51c66a95ecb4f50066e8e4"
    assert sha(source("academic.bin"))==meta["train_sha"] and sha(source("academic-dev.bin"))==meta["dev_sha"]
    tok = Path("docs/results/ktok-v0/ktok_32k.json")
    assert sha(tok)==TOKENIZER
    name = "validation-00000-of-00001"
    download(name,SHARDS[name],Path("wiki.parquet"))
    text = "".join(pq.read_table("wiki.parquet")["text"].to_pylist())
    ids = Tokenizer.from_file(str(tok)).encode(text).ids
    np.save("wiki.npy",[ids[i:i+2049] for i in np.linspace(0,len(ids)-2049,20,dtype=int)])
    worker(arm)


if __name__=="__main__":
    main(sys.argv[1])
