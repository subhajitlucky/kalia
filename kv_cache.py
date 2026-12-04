"""Incremental KV cache for KALIA's plain text trunk.

One buffer per layer, sized once per request. New keys and values are written
in place; attention reads a prefix view. There is no per-token ``torch.cat``,
which would copy the whole cache on every step and quietly undo the point of
caching.

The cache only knows shapes. ``model.py`` owns the attention semantics
(absolute RoPE offset, causal mask on prefill, no mask on decode) and refuses
configurations the cache does not cover.
"""

from __future__ import annotations

import torch


class KVCache:
    """Preallocated K/V buffers for one sequence.

    Parameters are deliberately explicit rather than derived from a model, so
    the cache can be unit-tested without constructing a checkpoint.
    """

    def __init__(
        self,
        n_layer: int,
        batch: int,
        n_kv_head: int,
        head_dim: int,
        max_len: int,
        *,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str = "cpu",
    ) -> None:
        if n_layer <= 0:
            raise ValueError("n_layer must be positive")
        if batch <= 0:
            raise ValueError("batch must be positive")
        if n_kv_head <= 0 or head_dim <= 0:
            raise ValueError("n_kv_head and head_dim must be positive")
        if max_len <= 0:
            raise ValueError("max_len must be positive")

        self.n_layer = int(n_layer)
        self.batch = int(batch)
        self.n_kv_head = int(n_kv_head)
        self.head_dim = int(head_dim)
        self.max_len = int(max_len)
        self.dtype = dtype
        self.device = torch.device(device)
        self.seen = 0

        shape = (self.batch, self.n_kv_head, self.max_len, self.head_dim)
        # empty, not zeros: only the written prefix is ever read. Allocating
        # zeros would touch 152 MB for the 150M model on every request.
        self._k = [
            torch.empty(shape, dtype=dtype, device=self.device)
            for _ in range(self.n_layer)
        ]
        self._v = [
            torch.empty(shape, dtype=dtype, device=self.device)
            for _ in range(self.n_layer)
        ]

    @property
    def remaining(self) -> int:
        return self.max_len - self.seen

    def _check_layer(self, layer: int) -> None:
        if not 0 <= layer < self.n_layer:
            raise IndexError(f"layer {layer} outside 0..{self.n_layer - 1}")

    def write(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> None:
        """Append one step's K/V at ``seen``. Shapes are checked, not inferred."""
        self._check_layer(layer)
        if k.dim() != 4:
            raise ValueError("k must be (batch, n_kv_head, tokens, head_dim)")
        t = k.size(2)
        if t <= 0:
            raise ValueError("cannot write an empty step")
        expected = (self.batch, self.n_kv_head, t, self.head_dim)
        if tuple(k.shape) != expected:
            raise ValueError(f"k has shape {tuple(k.shape)}, expected {expected}")
        if tuple(v.shape) != expected:
            raise ValueError(f"v has shape {tuple(v.shape)}, expected {expected}")
        if self.seen + t > self.max_len:
            raise ValueError(
                f"cache overflow: {self.seen} + {t} > {self.max_len}"
            )
        self._k[layer][:, :, self.seen:self.seen + t] = k
        self._v[layer][:, :, self.seen:self.seen + t] = v

    def view(
        self, layer: int, end: int | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the written prefix, including the step just written."""
        self._check_layer(layer)
        end = self.seen if end is None else int(end)
        if not 0 <= end <= self.max_len:
            raise ValueError(f"end {end} outside 0..{self.max_len}")
        return self._k[layer][:, :, :end], self._v[layer][:, :, :end]

    def advance(self, tokens: int) -> None:
        """Move the write head after the whole trunk has consumed the step."""
        tokens = int(tokens)
        if tokens <= 0:
            raise ValueError("advance must be positive")
        if self.seen + tokens > self.max_len:
            raise ValueError(
                f"cache overflow: {self.seen} + {tokens} > {self.max_len}"
            )
        self.seen += tokens

    def nbytes(self) -> int:
        return sum(
            tensor.numel() * tensor.element_size()
            for tensor in (*self._k, *self._v)
        )

    def __repr__(self) -> str:
        return (
            f"KVCache(layers={self.n_layer}, batch={self.batch}, "
            f"kv_heads={self.n_kv_head}, head_dim={self.head_dim}, "
            f"seen={self.seen}/{self.max_len}, dtype={self.dtype})"
        )
