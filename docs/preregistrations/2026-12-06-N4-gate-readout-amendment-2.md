# Amendment 2 — N4 eval numerics fix (v1 invalid)

Registered: **2026-12-06T12:30Z**, before any valid N4 eval result existed.

## What went wrong in v1

The v1 eval completed on L4 and returned **0/600 basic and 0/400 hard for
both arms, format rate 0.00%**. The raw generations are word salad, e.g.
`" spokeswoman ast467 greater WAR happiest concurrent ..."`. This is not a
math result; it is a broken inference instrument.

Cause: the eval cast **all weights to fp16** (`model.half()`), while training
used fp32 master weights with autocast. This codebase already has an fp16
overflow history (`2153d6f`, X40). The same N4 checkpoint evaluated on CPU in
fp32 produced coherent `"Let's solve step by step ... The answer is X."`
output at format rate 1.00 on the 10-problem smoke set
(`kalia-v150-run/evals/N4_smoke_quick_metrics.json`).

The v1 artifacts are preserved under
`kalia-n4-run/evals/invalid_v1_fp16/`. They are not used in any gate.

## v2, frozen before running

- **Identical** 600 basic + 400 hard problems, prompts (`Q: ...\nA:`),
  parser, `MAX_NEW=96`, endpoints, and gate thresholds.
- **Changed:** fp32 weights with `torch.autocast(cuda, bfloat16)` for the
  forward pass. No weight, data, or scoring change.
- **Numerics probe:** before the full run, the N4 arm must format at least
  50% of the first 25 basic problems (`The answer is N.`). If it does not,
  the kernel aborts, uploads `evals/N4_direct_V2_abort.diag.json`, and no
  gate is read.
- Gate readout remains the frozen paired bootstrap (10k) + exact McNemar
  from `2026-12-06-N4-gate-readout.md`.

This amendment changes inference numerics only. It was written with the v1
invalid artifacts in hand and no valid accuracy observed.
