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

import hashlib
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
    provenance: str = ""
    sensitivity: int = 0  # 0 public, 1 private, 2 local-only
    owner: str = ""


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
    def write(
        self,
        keys: torch.Tensor,
        values: torch.Tensor,
        texts: list[str] | None = None,
        provenance: list[str] | None = None,
        sensitivity: list[int] | None = None,
        owner: list[str] | None = None,
    ) -> None:
        keys = keys.detach().to(self.device).float()
        values = values.detach().to(self.device).float()
        assert keys.shape == values.shape and keys.dim() == 2 and keys.size(1) == self.dim
        n = keys.size(0)
        if n == 0:
            return
        texts = texts or [""] * n
        provenance = provenance or [""] * n
        sensitivity = sensitivity or [0] * n
        owner = owner or [""] * n
        assert len(texts) == len(provenance) == len(sensitivity) == len(owner) == n
        all_keys = torch.cat([self.keys, keys], dim=0)
        all_values = torch.cat([self.values, values], dim=0)
        all_records = self.records + [
            MemoryRecord(
                text=t,
                provenance=p,
                sensitivity=int(s),
                owner=o,
            )
            for t, p, s, o in zip(texts, provenance, sensitivity, owner)
        ]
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


class MemoryFabric:
    """2060 adaptation: ambient memory across namespaces and devices.

    A personal model should not have one flat memory. It has biology, code,
    personal, device-local and work memories. The fabric routes writes and
    merges retrieval across shards. `sync_from` is the smallest version of
    "my phone and laptop share the same memory": deduplicate by text (or key
    hash), keep the newest copy, and never silently drop a local-only shard.
    """

    def __init__(
        self,
        dim: int,
        capacity_per_namespace: int = 100_000,
        device: str | torch.device = "cpu",
    ):
        self.dim = dim
        self.capacity = capacity_per_namespace
        self.device = torch.device(device)
        self.shards: dict[str, PersistentMemory] = {}
        self.local_only: set[str] = set()
        self.audit_log: list[dict] = []

    def _audit(self, action: str, namespace: str, count: int = 0, detail: str = "") -> None:
        self.audit_log.append({
            "action": action,
            "namespace": namespace,
            "count": int(count),
            "detail": detail,
            "timestamp": time.time(),
        })

    def set_policy(self, namespace: str, local_only: bool = False) -> None:
        if local_only:
            self.local_only.add(namespace)
        else:
            self.local_only.discard(namespace)
        self._audit("policy", namespace, detail=f"local_only={local_only}")

    def namespaces(self) -> list[str]:
        return sorted(self.shards)

    def shard(self, namespace: str) -> PersistentMemory:
        if namespace not in self.shards:
            self.shards[namespace] = PersistentMemory(
                self.dim, capacity=self.capacity, device=self.device
            )
        return self.shards[namespace]

    @torch.no_grad()
    def write(
        self,
        namespace: str,
        keys: torch.Tensor,
        values: torch.Tensor,
        texts: list[str] | None = None,
        provenance: list[str] | None = None,
        sensitivity: list[int] | None = None,
        owner: list[str] | None = None,
    ) -> None:
        self.shard(namespace).write(
            keys, values, texts,
            provenance=provenance, sensitivity=sensitivity, owner=owner,
        )
        self._audit("write", namespace, keys.size(0))

    @torch.no_grad()
    def retrieve(
        self,
        query: torch.Tensor,
        top_k: int = 4,
        namespaces: list[str] | None = None,
        max_sensitivity: int = 2,
        requester: str = "",
    ) -> tuple[torch.Tensor, torch.Tensor, list[str]]:
        """Merge cosine top-k across shards. Query must be (dim,).

        ``max_sensitivity`` is the highest level the caller may read:
        0 public, 1 private, 2 local-only. Entries owned by another user are
        excluded unless ``requester`` matches.
        """
        if query.dim() != 1:
            raise ValueError("MemoryFabric.retrieve expects a single (dim,) query")
        names = namespaces or self.namespaces()
        all_vals, all_scores, all_names = [], [], []
        q = F.normalize(query.detach().to(self.device).float(), dim=-1)
        for name in names:
            mem = self.shards.get(name)
            if mem is None or len(mem) == 0:
                continue
            valid = [
                i for i, r in enumerate(mem.records)
                if r.sensitivity <= max_sensitivity
                and (not r.owner or r.owner == requester)
            ]
            if not valid:
                continue
            keys = F.normalize(mem.keys[valid], dim=-1)
            scores = q @ keys.T
            k = min(top_k, len(valid))
            vals, idx = scores.topk(k)
            all_vals.append(mem.values[valid][idx])
            all_scores.append(vals)
            all_names.extend([name] * k)
        if not all_vals:
            raise RuntimeError("memory fabric has no readable entries in the requested namespaces")
        values = torch.cat(all_vals, dim=0)
        scores = torch.cat(all_scores, dim=0)
        keep = min(top_k, scores.numel())
        top_scores, top_idx = scores.topk(keep)
        self._audit(
            "retrieve", ",".join(names), keep,
            detail=f"max_sensitivity={max_sensitivity};requester={requester}",
        )
        return values[top_idx], top_scores, [all_names[i] for i in top_idx.tolist()]

    @torch.no_grad()
    def as_tensors(
        self,
        namespaces: list[str] | None = None,
        max_sensitivity: int = 2,
        requester: str = "",
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Concatenate readable shards for the memory read adapter."""
        names = namespaces or self.namespaces()
        keys, values = [], []
        for name in names:
            mem = self.shards.get(name)
            if mem is None or len(mem) == 0:
                continue
            valid = [
                i for i, r in enumerate(mem.records)
                if r.sensitivity <= max_sensitivity
                and (not r.owner or r.owner == requester)
            ]
            if valid:
                keys.append(mem.keys[valid])
                values.append(mem.values[valid])
        if not keys:
            empty = torch.zeros(0, self.dim, device=self.device)
            return empty, empty
        return torch.cat(keys, dim=0), torch.cat(values, dim=0)

    @torch.no_grad()
    def sync_from(
        self,
        other: "MemoryFabric",
        namespaces: list[str] | None = None,
        max_sensitivity: int = 0,
    ) -> dict[str, int]:
        """Merge another fabric into this one. Returns added counts per namespace.

        Only entries at or below ``max_sensitivity`` sync (default: public only).
        Namespaces marked local-only on either side never leave the device.
        Deduplication is by non-empty text, else by key bytes. Existing entries
        win; new unique entries are appended. This is deliberately not a
        last-write-wins conflict resolver: losing a fact silently is worse than
        keeping a duplicate.
        """
        names = namespaces or other.namespaces()
        added: dict[str, int] = {}
        for name in names:
            if name in self.local_only or name in other.local_only:
                continue
            src = other.shards.get(name)
            if src is None or len(src) == 0:
                continue
            dst = self.shard(name)
            seen = {
                r.text if r.text else hashlib.sha256(k.cpu().numpy().tobytes()).hexdigest()
                for k, r in zip(dst.keys, dst.records)
            }
            new_keys, new_vals, new_texts = [], [], []
            new_prov, new_sens, new_owner = [], [], []
            for k, v, r in zip(src.keys, src.values, src.records):
                if r.sensitivity > max_sensitivity:
                    continue
                token = r.text if r.text else hashlib.sha256(k.cpu().numpy().tobytes()).hexdigest()
                if token in seen:
                    continue
                seen.add(token)
                new_keys.append(k)
                new_vals.append(v)
                new_texts.append(r.text)
                new_prov.append(r.provenance)
                new_sens.append(r.sensitivity)
                new_owner.append(r.owner)
            if new_keys:
                dst.write(
                    torch.stack(new_keys), torch.stack(new_vals), new_texts,
                    provenance=new_prov, sensitivity=new_sens, owner=new_owner,
                )
            added[name] = len(new_keys)
        self._audit("sync", ",".join(added), sum(added.values()),
                    detail=f"max_sensitivity={max_sensitivity}")
        return added

    @torch.no_grad()
    def consolidate(
        self,
        namespace: str,
        similarity: float = 0.98,
        min_usage: int = 0,
        max_entries: int | None = None,
    ) -> dict[str, int]:
        """2060 sleep cycle: dedup near-identical memories, merge values, keep the useful.

        This is deliberately conservative: it only merges entries whose keys are
        nearly identical, averages their values, and never invents a summary.
        A real 2060 consolidator would summarize; ours is auditable.
        """
        mem = self.shards.get(namespace)
        if mem is None or len(mem) == 0:
            return {"before": 0, "after": 0, "merged": 0, "dropped": 0}
        if not 0.0 < similarity <= 1.0:
            raise ValueError("similarity must be in (0, 1]")
        keys = F.normalize(mem.keys, dim=-1)
        keep: list[int] = []
        merged = 0
        dropped = 0
        for i in range(len(mem)):
            if mem.records[i].usage < min_usage:
                dropped += 1
                continue
            duplicate = None
            for j in keep:
                if float(keys[i] @ keys[j]) >= similarity:
                    duplicate = j
                    break
            if duplicate is None:
                keep.append(i)
                continue
            mem.values[duplicate] = (mem.values[duplicate] + mem.values[i]) / 2
            mem.records[duplicate].usage += mem.records[i].usage
            mem.records[duplicate].timestamp = max(
                mem.records[duplicate].timestamp, mem.records[i].timestamp
            )
            merged += 1
        if max_entries is not None and len(keep) > max_entries:
            keep = sorted(
                keep,
                key=lambda i: (mem.records[i].usage, mem.records[i].timestamp),
                reverse=True,
            )[:max_entries]
        before = len(mem)
        keep_t = torch.tensor(keep, dtype=torch.long, device=mem.keys.device)
        mem.keys = mem.keys[keep_t]
        mem.values = mem.values[keep_t]
        mem.records = [mem.records[i] for i in keep]
        after = len(mem)
        report = {
            "before": before,
            "after": after,
            "merged": merged,
            "dropped": before - after - merged,
        }
        self._audit("consolidate", namespace, after, detail=str(report))
        return report

    @torch.no_grad()
    def forget(self, namespace: str, indices: list[int]) -> None:
        if namespace in self.shards:
            self.shards[namespace].forget(indices)
            self._audit("forget", namespace, len(indices))

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "dim": self.dim,
                "capacity": self.capacity,
                "local_only": sorted(self.local_only),
                "audit_log": self.audit_log,
                "shards": {
                    name: {
                        "keys": mem.keys.cpu(),
                        "values": mem.values.cpu(),
                        "records": [r.__dict__ for r in mem.records],
                    }
                    for name, mem in self.shards.items()
                },
            },
            path,
        )

    @classmethod
    def load(cls, path: str | Path, device: str | torch.device = "cpu") -> "MemoryFabric":
        payload = torch.load(path, map_location="cpu", weights_only=False)
        fabric = cls(payload["dim"], payload["capacity"], device)
        fabric.local_only = set(payload.get("local_only", []))
        fabric.audit_log = payload.get("audit_log", [])
        for name, shard in payload["shards"].items():
            mem = PersistentMemory(fabric.dim, capacity=fabric.capacity, device=fabric.device)
            mem.keys = shard["keys"].to(fabric.device)
            mem.values = shard["values"].to(fabric.device)
            mem.records = [MemoryRecord(**r) for r in shard["records"]]
            fabric.shards[name] = mem
        return fabric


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

    # 2060 fabric: namespaces, merged retrieval, cross-device sync, dedup.
    fabric = MemoryFabric(dim, capacity_per_namespace=4)
    fabric.write("biology", keys[:5], values[:5],
                 texts=[f"fact-{i}" for i in range(5)])
    fabric.write("code", keys[5:10], values[5:10],
                 texts=[f"code-{i}" for i in range(5)])
    assert fabric.namespaces() == ["biology", "code"]
    assert len(fabric.shards["biology"]) == 4
    fvals, fscores, fnames = fabric.retrieve(h[0, 0], top_k=3)
    assert fvals.shape == (3, dim) and len(fnames) == 3
    fk, fv = fabric.as_tensors()
    assert fk.shape == (8, dim) and fv.shape == (8, dim)

    other = MemoryFabric(dim, capacity_per_namespace=4)
    other.write("biology", keys[:2], values[:2], texts=["fact-1", "fact-2"])
    other.write("personal", keys[10:12], values[10:12], texts=["personal-1", "personal-2"])
    added = fabric.sync_from(other)
    assert added["biology"] == 0, added
    assert added["personal"] == 2, added
    assert fabric.namespaces() == ["biology", "code", "personal"]

    fabric_path = "/kaggle/working/memory_fabric_smoke.pt"
    fabric.save(fabric_path)
    loaded_fabric = MemoryFabric.load(fabric_path)
    assert loaded_fabric.namespaces() == fabric.namespaces()
    assert len(loaded_fabric.shards["personal"]) == 2

    # 2060 sleep cycle: near-identical keys merge, values average, count drops.
    cons = MemoryFabric(dim, capacity_per_namespace=16)
    cons.write("bio", keys[:6], values[:6], texts=[f"bio-{i}" for i in range(6)])
    cons.write("bio", keys[:2] + 0.0001, values[:2], texts=["dupe-0", "dupe-1"])
    report = cons.consolidate("bio", similarity=0.99)
    assert report["merged"] == 2, report
    assert report["after"] == 6, report
    assert len(cons.shards["bio"]) == 6

    # 2065 governance: provenance, sensitivity, owner, local-only shards, audit.
    gov = MemoryFabric(dim, capacity_per_namespace=8)
    gov.set_policy("phone", local_only=True)
    gov.write(
        "bio", keys[:3], values[:3],
        texts=["pub", "priv", "local"],
        provenance=["web", "book", "phone"],
        sensitivity=[0, 1, 2],
        owner=["", "", "me"],
    )
    gov.write("phone", keys[:1], values[:1], texts=["phone-note"],
              provenance=["phone"], sensitivity=[2], owner=["me"])
    pub_vals, _, pub_names = gov.retrieve(h[0, 0], top_k=3, max_sensitivity=0)
    assert pub_names == ["bio"], pub_names
    full_vals, _, full_names = gov.retrieve(
        h[0, 0], top_k=3, max_sensitivity=2, requester="me"
    )
    assert len(full_names) == 3, full_names

    src = MemoryFabric(dim, capacity_per_namespace=8)
    src.write("bio", keys[:2], values[:2], texts=["pub2", "priv2"],
              provenance=["web2", "book2"], sensitivity=[0, 1])
    src.write("phone", keys[:1], values[:1], texts=["phone-other"],
              provenance=["phone2"], sensitivity=[0])
    added_gov = gov.sync_from(src, max_sensitivity=0)
    assert added_gov["bio"] == 1, added_gov
    assert "phone" not in added_gov, added_gov
    assert len(gov.audit_log) >= 6

    print(json.dumps({
        "smoke": "ok",
        "identity_init": True,
        "adapter_params": sum(p.numel() for p in adapter.parameters()),
        "memory_entries": len(mem),
        "retrieved": idx.tolist(),
        "fabric_namespaces": fabric.namespaces(),
        "fabric_entries": sum(len(s) for s in fabric.shards.values()),
        "fabric_retrieved": fnames,
        "consolidated": report,
        "governance": {
            "public_reads": len(pub_names),
            "full_reads": len(full_names),
            "synced": added_gov,
            "audit_events": len(gov.audit_log),
        },
        "device": str(h.device),
    }, indent=2))


if __name__ == "__main__":
    _smoke()
