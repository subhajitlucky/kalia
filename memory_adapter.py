"""Persistent memory adapter for KALIA 150M — the 2055 adaptation we can build now.

The 2055 idea is a personal cognitive kernel with memory it can read, write and
forget without retraining the base model. This module implements the smallest
honest version:

- ``PersistentMemory``: a key/value store with timestamps, usage counts,
  capacity eviction, save/load.
- ``MemoryReadAdapter``: cross-attention from the frozen 150M hidden states
  into that memory, with a zero-initialised output projection. At init it is
  exactly the base model.
- ``MemoryAugmentedModel``: wraps a frozen ``GPT``; trains only the adapter.

This is a capability module, not a new base checkpoint. The base weights stay
frozen; the adapter learns when the memory is useful.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class MemoryRecord:
    text: str = ""
    timestamp: float = field(default_factory=time.time)
    usage: int = 0


class PersistentMemory:
    """Key/value memory with FIFO capacity eviction and usage tracking."""

    def __init__(self, dim: int, capacity: int = 100_000, device: str | torch.device = "cpu"):
        self.dim = dim
        self.capacity = capacity
        self.device = torch.device(device)
        self.keys = torch.zeros(0, dim, device=self.device)
        self.values = torch.zeros(0, dim, device=self.device)
        self.records: list[MemoryRecord] = []

    def __len__(self) -> int:
        return self.keys.size(0)

    @torch.no_grad()
    def write(self, keys: torch.Tensor, values: torch.Tensor, texts: list[str] | None = None) -> None:
        keys = keys.detach().to(self.device).float()
        values = values.detach().to(self.device).float()
        assert keys.shape == values.shape and keys.dim() == 2 and keys.size(1) == self.dim
        n = keys.size(0)
        if n == 0:
            return
        texts = texts or [""] * n
        all_keys = torch.cat([self.keys, keys], dim=0)
        all_values = torch.cat([self.values, values], dim=0)
        all_records = self.records + [MemoryRecord(text=t) for t in texts]
        overflow = len(all_keys) - self.capacity
        if overflow > 0:
            # FIFO is deliberate: predictable, auditable, no silent score-based
            # deletion of a fact the user wanted kept.
            all_keys = all_keys[overflow:]
            all_values = all_values[overflow:]
            all_records = all_records[overflow:]
        self.keys, self.values, self.records = all_keys, all_values, all_records

    @torch.no_grad()
    def retrieve(self, query: torch.Tensor, top_k: int = 4) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Cosine top-k. query: (dim,) or (B, dim). Returns values, scores, indices."""
        if len(self) == 0:
            raise RuntimeError("memory is empty")
        q = query.detach().to(self.device).float()
        single = q.dim() == 1
        if single:
            q = q.unsqueeze(0)
        q = F.normalize(q, dim=-1)
        k = F.normalize(self.keys, dim=-1)
        scores = q @ k.T
        top = min(top_k, len(self))
        vals, idx = scores.topk(top, dim=-1)
        out = self.values[idx]
        for row in idx.reshape(-1).tolist():
            self.records[row].usage += 1
        if single:
            out, vals, idx = out[0], vals[0], idx[0]
        return out, vals, idx

    @torch.no_grad()
    def forget(self, indices: list[int]) -> None:
        keep = [i for i in range(len(self)) if i not in set(indices)]
        self.keys = self.keys[keep]
        self.values = self.values[keep]
        self.records = [self.records[i] for i in keep]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "dim": self.dim,
                "capacity": self.capacity,
                "keys": self.keys.cpu(),
                "values": self.values.cpu(),
                "records": [r.__dict__ for r in self.records],
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path, device: str | torch.device = "cpu") -> "PersistentMemory":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        mem = cls(payload["dim"], payload["capacity"], device)
        mem.keys = payload["keys"].to(mem.device)
        mem.values = payload["values"].to(mem.device)
        mem.records = [MemoryRecord(**r) for r in payload["records"]]
        return mem


class MemoryReadAdapter(nn.Module):
    """Gated cross-attention from hidden states into persistent memory.

    The output projection is zero-initialised, so at step 0 the model is exactly
    the frozen base. Only the gate and the read path train.
    """

    def __init__(self, dim: int, heads: int = 4, dropout: float = 0.0):
        super().__init__()
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.out = nn.Linear(dim, dim)
        self.gate = nn.Linear(dim, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)
        nn.init.constant_(self.gate.bias, -4.0)

    def forward(self, h: torch.Tensor, mem_keys: torch.Tensor, mem_values: torch.Tensor) -> torch.Tensor:
        """h: (B,T,D); mem_keys/values: (M,D). Returns (B,T,D)."""
        if mem_keys.numel() == 0:
            return h
        b = h.size(0)
        k = mem_keys.unsqueeze(0).expand(b, -1, -1)
        v = mem_values.unsqueeze(0).expand(b, -1, -1)
        read, _ = self.attn(h, k, v, need_weights=False)
        g = torch.sigmoid(self.gate(h))
        return h + g * self.out(read)


class MemoryAugmentedModel(nn.Module):
    """Frozen base + trainable memory adapter.

    The adapter reads after the final transformer block and before ``lm_head``.
    That is the minimal insertion point: it cannot corrupt the base trunk, and
    the zero-init projection makes the first forward identical to the base.
    """

    def __init__(self, base: nn.Module, memory: PersistentMemory, heads: int = 4):
        super().__init__()
        self.base = base
        self.memory = memory
        self.adapter = MemoryReadAdapter(base.cfg.n_embd, heads=heads)
        for p in self.base.parameters():
            p.requires_grad_(False)

    def trainable_parameters(self):
        return self.adapter.parameters()

    def forward(self, idx, targets=None, attn_mask=None, loss_mask=None):
        h = self.base.trunk_state(idx, attn_mask)
        if len(self.memory) > 0:
            h = self.adapter(h, self.memory.keys, self.memory.values)
        logits = self.base.lm_head(h)
        return self.base._finish(logits, targets, loss_mask)


def _smoke() -> None:
    """Kaggle CPU/GPU smoke: identity init, forward, backward, memory I/O."""
    torch.manual_seed(0)
    dim, batch, seq, mem_n = 64, 2, 16, 32
    h = torch.randn(batch, seq, dim)
    keys = torch.randn(mem_n, dim)
    values = torch.randn(mem_n, dim)

    adapter = MemoryReadAdapter(dim, heads=4)
    out = adapter(h, keys, values)
    assert out.shape == h.shape
    assert torch.allclose(out, h, atol=1e-6), "zero-init adapter must be identity"

    target = torch.randn_like(out)
    loss = F.mse_loss(out, target)
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in adapter.parameters())

    mem = PersistentMemory(dim, capacity=8)
    mem.write(keys, values, texts=[f"fact-{i}" for i in range(mem_n)])
    assert len(mem) == 8
    vals, scores, idx = mem.retrieve(h[0, 0], top_k=3)
    assert vals.shape == (3, dim) and idx.shape == (3,)
    path = "/kaggle/working/memory_smoke.pt"
    mem.save(path)
    loaded = PersistentMemory.load(path)
    assert len(loaded) == 8 and loaded.dim == dim
    print(json.dumps({
        "smoke": "ok",
        "identity_init": True,
        "adapter_params": sum(p.numel() for p in adapter.parameters()),
        "memory_entries": len(mem),
        "retrieved": idx.tolist(),
        "device": str(h.device),
    }, indent=2))


if __name__ == "__main__":
    _smoke()
