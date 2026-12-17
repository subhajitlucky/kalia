"""Frozen X64. No changes to the original model or serving path."""
import torch
from torch import nn


class Retrofit(nn.Module):
    def __init__(self, core, arm):
        super().__init__()
        assert (core.cfg.n_layer, core.cfg.n_embd, core.cfg.vocab_size)==(38,512,50257)
        assert core.supports_kv_cache() and core.adapter is None
        self.core=core.requires_grad_(False).eval()
        self.arm=arm
        self.enabled=True
        if arm=="loop":
            self.gate=nn.Parameter(torch.zeros(512))
        elif arm=="memory":
            self.table=nn.Embedding(131072,64)
            self.read=nn.Linear(64,512,bias=False)
            nn.init.zeros_(self.read.weight)
        else:
            raise ValueError(arm)

    def delta(self):
        return {k:v for k,v in self.named_parameters() if not k.startswith("core.")}

    def forward(self, ids):
        m=self.core
        h=m.tok_emb(ids)
        if self.enabled and self.arm=="memory":
            previous=nn.functional.pad(ids[:,:-1],(1,0),value=50256)
            key=((previous*50257)^ids)%self.table.num_embeddings
            h=h+self.read(self.table(key))*(ids!=50256).unsqueeze(-1)
        for i,block in enumerate(m.blocks):
            h=block(h)
            if self.enabled and self.arm=="loop" and i==27:
                repeat=h
                for j in range(10,28):
                    repeat=m.blocks[j](repeat)
                h=h+self.gate.tanh()*(repeat-h)
        logits=m.lm_head(m.norm_f(h))
        return m._finish(logits,None,None)[0]
