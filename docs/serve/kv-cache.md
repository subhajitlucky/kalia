# KV cache: the design and why it is this one

KALIA's server currently recomputes the whole prefix for every new token. This
note records the cache design, the alternatives rejected, and the gate a cache
must pass before it becomes the default.

## The workload decides

| property | value |
|---|---|
| batch | 1 |
| users | 1 |
| context | 1,024 tokens |
| model | 58M or 150M, fp32 CPU |
| requests | short generations, one at a time |

That rules out most of what "KV cache research" is about. PagedAttention
(Kwon et al., 2023) manages fragmented blocks across many concurrent
sequences; KV quantization (KIVI, 2024) and heavy-hitter eviction (H2O, 2023)
buy long-context memory; prefix caching helps repeated identical prefixes.
None of those problems exist here at a scale that pays for the added risk.

The win that does exist is the textbook one: stop recomputing the prefix.
Preallocate per-layer K/V, write in place, and attend incrementally.

## Decision matrix

| option | what it optimises | fits KALIA? | verdict |
|---|---|---|---|
| Preallocated incremental cache | decode recompute | batch 1, 1K ctx | **chosen** |
| HF `DynamicCache`-style list | generic model support | copies via `cat` each step | reference only |
| PagedAttention | multi-request memory | single sequence | reject |
| KV quantization | 100K+ contexts | 1K ctx, 152 MB fp32 | reject |
| Eviction / sliding window | long context | changes behaviour | reject |
| Prefix cache | repeated prefixes | chat turns differ | later, if ever |
| Speculative decoding | decode latency | needs a draft model | orthogonal |

## Design

`kv_cache.py` owns a `KVCache`:

- one `(batch, n_kv_head, max_len, head_dim)` buffer per layer for K and V;
- the buffers are sized to `prompt + max_new_tokens`, capped at the context;
- new K/V are written into the buffer at `seen`; attention reads
  `[:seen + t]`, so there is no per-token `torch.cat` and no O(n²) copying;
- K/V are stored **unexpanded**; GQA expansion happens after the read.

The model plumbing is additive:

- `apply_rope(..., offset=0)` slices the table at the absolute position. The
  default reproduces the old behaviour exactly.
- `CausalSelfAttention.forward_with_cache` writes K/V, then attends. A
  single-token decode uses `is_causal=False` against the full cache; a
  full-prompt prefill uses `is_causal=True`.
- `Block.forward_with_cache` and `GPT.forward_with_cache` run the plain text
  trunk. The training `forward` path is untouched.

The cache is refused for configurations it does not cover: `n_loops > 1`,
memory/CRB/event workspaces, the copy head, and gated/branch residuals. Those
read across chunks or change the block geometry; a token-local cache would be
wrong for them.

## Correctness invariants

1. **Absolute RoPE offset.** Cached K/V at position `p` must use row `p` of the
   RoPE table, not row 0.
2. **No causal mask on decode.** One query against `seen + 1` keys is already
   causal; `is_causal=True` with `q_len=1` would hide keys.
3. **Unexpanded GQA.** Storing expanded heads would multiply cache memory and
   break the head mapping.
4. **No document mask.** The served checkpoints use the plain causal path; the
   cache raises if a mask is passed.
5. **Exact context cap.** Generation stops at the context limit instead of
   silently rolling the window and shifting every position.

## Gate

Local, random-weight tests (no real weights on the laptop):

- cached prefill logits equal a full forward;
- teacher-forced cached decode equals a recompute at every step;
- RoPE offset, GQA, NoPE, `qk_norm`, `logit_softcap` variants;
- overflow and non-empty-prefill misuse raise.

Kaggle CPU, real checkpoints:

- prefill and 32 teacher-forced decode steps: max logit difference `< 1e-4`;
- greedy 64-token continuation token-identical;
- speed at prompt 128 + 256 new tokens at least **2×**;
- no more than 10% slower at 32 new tokens.

Only then does `--kv-cache` become the server default. If the measurement
disagrees, the measurement wins and the cache stays off.

## Result — 2026-12-04

Kernel **subhajitlucky/kalia-kv-bench** (Kaggle CPU, 4 threads,
`torch 2.11.0+cpu`, commit `0a372aa`) loaded both checkpoints and passed every
check.

| model | prefill diff | decode diff | argmax | greedy | cache @ 1K |
|---|---:|---:|---:|---:|---:|
| 58M | 1.62e-5 | 3.89e-5 | 32/32 | identical | 41.9 MB |
| 150M | 2.05e-5 | 5.25e-5 | 32/32 | identical | 159.4 MB |

Tokens/second, cached against the old full-recompute path:

| prompt + new | 58M | 150M |
|---|---:|---:|
| 16 + 32 | 2.95× | 3.09× |
| 128 + 32 | 7.51× | 5.72× |
| 128 + 128 | 12.24× | 6.79× |
| 128 + 256 | 16.91× | 14.96× |
| 512 + 128 | 29.49× | 24.08× |

The gate passed, so `--kv-cache` is the server default. `--no-kv-cache` keeps
the old path for comparison or debugging.

## References

- N. Shazeer, *Fast Transformer Decoding: One Write-Head is All You Need*,
  arXiv:1911.02150, 2019.
- W. Kwon et al., *Efficient Memory Management for Large Language Model
  Serving with PagedAttention*, SOSP 2023, arXiv:2309.06180.
- Z. Liu et al., *KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV
  Cache*, arXiv:2402.02750, 2024.
- Z. Zhang et al., *H2O: Heavy-Hitter Oracle for Efficient Generative
  Inference of Large Language Models*, NeurIPS 2023, arXiv:2306.14048.
- Hugging Face `transformers`, `DynamicCache` and `modeling_llama.py`
  (interface and mask conventions).
- `llama.cpp`, `llama_kv_cache` (contiguous preallocated cells, batch-1 CPU).

The references are read for conventions and for reasons to reject complexity.
The implementation is KALIA's own; no weights or inference code are borrowed.
