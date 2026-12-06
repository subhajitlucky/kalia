# X65 chat eval — numerics note

Registered: **2026-12-06T12:30Z**, before the chat eval produced any result.

The chat eval kernel originally cast the full model to fp16 and decoded with
the new incremental KV cache. The N4 eval v1 showed that full-fp16 inference
on this architecture produces word salad, so the chat eval is changed before
it runs:

- fp32 weights with `torch.autocast(cuda, bfloat16)`;
- full-recompute greedy decode as the reference (the KV cache is not assumed
  correct until it agrees with the reference, D118);
- prompts, stop rule (`\nUser:`), `MAX_NEW=64`, C-1..C-7 bars, and the C-8a
  regression gate are unchanged.

No chat result had been observed when this note was written.
