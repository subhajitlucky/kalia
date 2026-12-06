# Pre-registration — N4 gate readout

Registered: **2026-12-06T05:28Z**, while `subhajitlucky/kalia-n4-eval` v1 is
still **QUEUED** and before any eval result has been read.

This does not change the gate frozen on 2026-12-04. It fixes the readout, the
statistics, and the GPU-allocation decision so the result cannot be re-read
after the fact.

## Question

Did **384.8M** additional tokens of diverse v2 math/code (X64 → N4) improve
held-out arithmetic without breaking general capability?

## Artifacts under test

| arm | HF repo | step | tokens | provenance |
|---|---|---:|---:|---|
| X64 base | `kalia-lm/kalia-v150-run` | 4,801 | 2,517,106,688 | final X64 checkpoint, last ckpt upload 2026-11-29T19:05Z |
| N4 | `kalia-lm/kalia-n4-run` | 5,535 | 2,901,934,080 | final v1 checkpoint, uploaded 2026-12-06T04:40Z; SHA-256 `b9f6dff3c3cbce534cfb54f8c3fc04b41aadd08914471d1841934f681a03ecf5` |

N4 update from X64: **384,827,392 tokens** (target ~370M). The N4 repo history
was squashed from 77 commits to 1 on 2026-12-06 to clear the org storage limit;
the current tree and checkpoint SHA are unchanged and match the local backup.

## Endpoints

| role | endpoint | details |
|---|---|---|
| primary | exact match, 600 basic v2 problems | `v2/eval_problems.json`; prompt `Q: ...\nA:`; greedy; `MAX_NEW=96` |
| secondary, exploratory | exact match, 400 v4 hard problems | not a gate; 18/400 gold solutions exceed 96 tokens, so this is a lower bound |
| format | regex `The answer is\s*(-?\d+)` on basic | gate bar 0.90 |
| general | 9-task suite, 2,000 samples/task | same tasks/versions as the X64 final evaluation |

Why the basic 600 is primary: every gold solution in it is ≤85 GPT-2 tokens,
so `MAX_NEW=96` does not truncate the reference answer. The hard set has a
4.5% truncation rate at 96 tokens; it is diagnostic only.

## Frozen gate (from `docs/plans/2026-11-30-n4-10b-corpus.md`)

| gate | bar |
|---|---|
| math | N4 basic accuracy **strictly greater** than base in the same run |
| answer format | **≥ 0.90** on the basic set |
| 9-task mean | **≥ 0.4335** (≤1.0 pp below X64's 0.4435) |
| per-task guard | no task more than **3.0 pp** below its X64 value |

## Readout protocol

- Pair the two arms by problem index; assert identical `q` and `gold`.
- Compute the paired delta, a **10,000-resample paired bootstrap** 95% CI, an
  exact two-sided **McNemar** test, the discordant counts `b`/`c`, and the
  minimum detectable effect at 80% power.
- Report overall, basic, hard, and per-family accuracy and format rates.
- Power: at n=600 and p≈0.30 the unpaired SE is ~2.65 pp. The paired SE is
  smaller only if the arms agree on which problems are hard. A +3 pp point
  estimate is therefore not automatically a proven gain.
- Bands:
  - **strong**: delta ≥ +3.0 pp and the 95% CI lower bound > 0;
  - **weak**: 0 < delta < +3.0 pp, or the CI includes 0;
  - **fail**: delta ≤ 0.

The gate's "math > base" is read from the point estimate. Only a **strong**
result is allowed to justify more N4 GPU time.

## Decision table

| math | 9-task | decision |
|---|---|---|
| strong | pass | N4 is a real math specialization. Ship it as a stage checkpoint, **not** the public base. Do **not** auto-extend to 1B this quota week: the binding public-base gate is general 9-task ≥0.468, and the v3 corpus is math/code-only. Spend the remaining GPU on the 150M human-written SFT chat and a general-data pilot. |
| weak | pass | Positive but unproven. Do not spend more GPU on N4. Ship only if the regression passes and the checkpoint is useful; prioritise SFT and general data. |
| fail | any | Stop N4; log the null; pivot to SFT and general data. |
| any | fail | Do not ship or promote. Public base stays v0.3.1. |

No outcome promotes the public base. v0.3.1 stays until the 9-task mean clears
**0.468** and the capability regression passes.

## Cost

| item | cost |
|---|---:|
| direct eval, 1,000 problems × 2 arms | ~0.7–1.2 GPU-h (already queued) |
| 9-task regression | ~1.5–2.5 GPU-h, only after a non-fail math result |
| CPU readout | rejected, see below |

### Why not CPU

The eval as written is **4.74 PFLOP**:

```
1,000 problems × 2 arms × 8,016 token-forwards/problem × 2 × 147.8M params
```

That is 5.0 h at this laptop's measured 265 GFLOPS peak with 4 threads, and
**15–40 h realistic** because batch-1 decode is memory-bandwidth-bound, not
matmul-bound. The kernel also asserts `device == "cuda"`. Laptop model tests
are disallowed by the standing rules, and a Kaggle CPU run would consume a
separate quota for longer than the GPU queue is likely to last. Waiting for
the T4 is strictly cheaper.

## Falsifiers

- N4 basic accuracy ≤ base.
- Basic format < 0.90.
- 9-task mean < 0.4335, or any task >3.0 pp below X64.
- A paired CI that includes 0: a positive but unproven delta, not a capability
  claim.

## Artifacts

- Readout: `tools/analyze_n4_gate.py`
- Direct eval kernel: `tools/kalia_n4_eval_kernel.py`
- Regression kernel: `tools/kalia_n4_regression_kernel.py`
- Result, once complete: `kalia-lm/kalia-n4-run` → `evals/N4_direct_*.json`,
  `evals/bench_9task.json`
