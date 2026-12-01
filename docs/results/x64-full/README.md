# X64 v150 full run

Status: **prepared, starts 2026-11-14.** Smoke passed: init val 2.7731,
throughput 6.5–6.9k tok/s on 2×T4. Public base remains v0.3.1.

## Session log

| session | date | steps | tokens | session val | tok/s | notes |
|---:|---|---:|---:|---:|---:|---|
| 1 | 2026-11-14 | 458 | 240,123,904 | 2.7629 | ~8.9k | init 2.7731 → 2.7629; 7.5h; checkpoint uploaded |
| 2 | 2026-11-15 | 899 | 471,334,912 | 2.7583 | ~8.7k | resumed from HF; +441 steps; checkpoint uploaded |
| 3 | 2026-11-15 | 1,340 | 702,545,920 | 2.7578 | ~8.5k | resumed; +441 steps; step-1000 val 2.7553 |
| 4 | 2026-11-15 | 1,661 | 870,842,368 | 2.7676 | ~8.5k | data replay bug; val regressed; reverted to session 3 |
| 5 | 2026-11-21 | 1,788 | 937,426,944 | 2.7185 | ~8.8k | resumed session 3; fixed sampler; −0.039 nats |
| 6 | 2026-11-22 | 2,221 | 1,164,443,648 | 2.6982 | ~8.4k | crossed S-1 (≤2.70); resumed session 5 |
| 7 | 2026-11-22 | 2,671 | 1,400,373,248 | 2.6789 | ~8.4k | S-1 margin 0.021; resumed session 6 |
| 8 | 2026-11-24 | 3,057 | 1,602,748,416 | 2.6619 | ~8.5k | 6.5h cap; S-1 margin 0.038 |
| 8b | 2026-11-24 | 3,079 | 1,614,282,752 | 2.6595 | ~8.5k | 25-min top-up; +22 steps |
| 9 | 2026-11-28 | 3,508 | 1,839,202,304 | 2.6450 | ~8.5k | S-1 margin 0.055; resumed session 8b |
| 10 | 2026-11-29 | 3,958 | 2,075,131,904 | 2.6311 | ~8.5k | S-1 margin 0.069; resumed session 9 |
| 11 | 2026-11-29 | 4,401 | 2,307,391,488 | 2.6164 | ~8.5k | S-1 margin 0.084; resumed session 10 |
| 12 | 2026-11-29 | 4,801 | 2,517,106,688 | 2.6081 | ~8.7k | final; training complete; 31 steps past 4,770 at LR floor |
| 13 | 2026-12-05 | | | | | |
| 14 | 2026-12-06 | | | | | |
| 15 | 2026-12-07 | | | | | eval / retry |
| 16 | 2026-12-08 | | | | | eval / retry |

## Final evaluation — 2026-11-30

| metric | value |
|---|---:|
| held-out val | **2.5906** |
| bpB | **0.8469** |
| val tokens | 819,200 (100 batches) |
| 9-task mean | **0.4435** |
| v0.3.1 mean | 0.4258 |
| delta | **+1.77 pp (+4.16%)** |

### Per-task (acc)

| task | v0.3.1 | X64 150M | delta |
|---|---:|---:|---:|
| ARC-Easy | 0.480 | **0.5035** | +2.35 |
| ARC-Challenge | 0.201 | **0.2176** | +1.66 |
| BoolQ | 0.544 | **0.5895** | +4.55 |
| HellaSwag | 0.324 | **0.3320** | +0.80 |
| LAMBADA | 0.270 | **0.2865** | +1.65 |
| OpenBookQA | 0.164 | **0.1800** | +1.60 |
| PIQA | 0.620 | **0.6306** | +1.06 |
| SciQ | 0.708 | **0.7390** | +3.10 |
| WinoGrande | 0.523 | 0.5130 | −1.00 |
| **mean** | **0.4258** | **0.4435** | **+1.77** |

### Decision

- **S-1 passes** (2.5906 ≤ 2.70).
- **S-2 fails** (0.4435 < 0.468, +10% gate).
- S-3 capability regression not run because S-2 failed.
- **No promotion. v0.3.1 remains the public base.**
- The 150M is a research base, not the league leader. The 2.4B-token
  corpus is the ceiling; the next lever is 10B+ tokens, not more steps on the
  same data.

Artifacts: `evals/final_val.md`, `evals/bench_9task.json`,
`evals/eval_manifest.json` in `kalia-lm/kalia-v150-run`.

## Final gates

| gate | threshold | result |
|---|---|---|
| S-1 held-out val | ≤ 2.70 | **PASS** (2.5906) |
| S-2 9-task mean | ≥ 0.468 | **FAIL** (0.4435) |
| S-3 capability regression | all bars | not run (S-2 fail) |
| S-4 provenance | own weights, no distillation | PASS |

## Execution notes (2026-11-14)

- **HF Secrets unavailable.** `UserSecretsClient` returned a connection error.
  Fallback: a private Kaggle dataset `subhajitlucky/kalia-hf-token` containing
  `token.txt`. The kernel reads it only if the secret is unavailable.
- **First full attempt failed** because the kernel passed
  `[python, train.py, ...]` to `torch.distributed.run`; torchrun tried to
  execute the Python ELF as a script. Fixed by passing `train.py` as the
  entrypoint.
- **Second full attempt failed** with a 600-second NCCL timeout at step 24:
  rank 0 was uploading a multi-GB checkpoint to HF while rank 1 waited at the
  next collective. Fixed by training without `--hub-repo` and uploading the
  final checkpoint from the kernel **after torchrun exits**.
- Session 1 started at **07:28 UTC**; init val **2.7731**; training running.

**Data-order bug (session 4).** The data generator was seeded with only
`(seed, rank)`. Every resumed session therefore restarted the same random
stream and replayed the same windows. Session 4's val regression
(2.7578 → 2.7676) is a data-repetition artifact, not a capacity result.
`train.py` now offsets the generator seed by the absolute `start_step`.
Session 5 resumes from the **session-3 checkpoint** (`f7a681d`) so the
replayed session-4 weights are not used. The session-4 checkpoint remains in
HF history but is not the resume point.

**Security:** the `kalia-hf-token` Kaggle dataset contains the HF write token.
Delete the dataset and rotate the token after the 120h run.

## Artifacts

- Config: `configs/kalia-v150-session.yaml`
- Kernel: `subhajitlucky/kalia-x64-v150-full5` (final T4 session)
- HF checkpoints: `kalia-lm/kalia-v150-run`
- Runbook: `docs/plans/2026-11-14-x64-full-run.md`

## N1 tool-loop null — 2026-11-30

**Question:** can the frozen 150M call a calculator zero-shot?

- 80 held-out arithmetic word problems; 2 templates never shown in the
  few-shot prompt.
- Arms: direct answer / `EXPR:` + Python execution / one repair.
- Greedy decoding, 48 new tokens, Kaggle GPU.

| metric | value |
|---|---:|
| direct accuracy | **0.0125** |
| tool accuracy | **0.0000** |
| tool + repair accuracy | **0.0000** |
| tool-call rate | **0.0375** |
| tool execution rate | **0.0250** |
| repair execution rate | **0.0625** |
| gate (≥10 pp, ≥80% calls, ≥90% exec) | **FAIL** |

**Interpretation.** The base 150M is a next-token model, not an
instruction-follower. It does not reliably produce the `EXPR:` format, so the
calculator never gets a usable expression. This is not evidence that a 150M
cannot use tools; it is evidence that **zero-shot tool use fails at this
checkpoint**. The next test is a small tool-use SFT/LoRA on the frozen base,
then the same N1 evaluation.

**Base unchanged.** The checkpoint was frozen; no training, no weight changes.
Artifacts: `evals/N1_metrics.json`, `evals/N1_results.json`.

## N2 tool-LoRA null — 2026-11-30

**Question:** can a small tool-use LoRA teach the frozen 150M to emit a valid
`EXPR:` that the calculator can execute?

- Rank-16 LoRA, **5,369,856 trainable params**, 2 epochs / 1,000 steps on
  8,000 examples from the four N1 training templates.
- Evaluation: the same 80 held-out problems and two unseen templates as N1.

| metric | value |
|---|---:|
| tool-call rate | **1.0000** |
| tool execution rate | **0.0000** |
| tool accuracy | **0.0000** |
| final training loss | ~0.003 |
| gate | **FAIL** |

**Interpretation.** The LoRA learned the interface — every answer contained
something after `EXPR:` — but it did not learn the expression grammar. On the
held-out templates it degenerated into repeated digits (`3 3 3 ...`,
`13 13 13 ...`), which the executor correctly rejected. The training loss
near zero shows memorization of the training templates, not arithmetic
generalization.

**Next.** Do not add more epochs blindly. The next tool experiment should
constrain the output grammar (digits/operators only) or turn the task into
classification over candidate expressions, then rerun N1/N2 unchanged.

**Base unchanged.** LoRA only; no base weight changes. Artifacts:
`evals/N2_metrics.json`, `evals/N2_results.json`, `evals/N2_tool_lora.pt`.

## N3b candidate-ranking null — 2026-11-30

**Question:** even if the 150M cannot generate an expression, can it **rank** a
correct candidate above wrong ones?

- 80 held-out problems, **16 candidates** each; gold expression included.
- Frozen 150M scored each candidate by mean token log-probability; top one
  executed and compared with the gold answer.
- CPU-only; no training.

| metric | value |
|---|---:|
| gold in candidates | **100%** |
| mean gold rank | **6.23 / 16** |
| top-1 is gold | **0%** |
| top-1 answer accuracy | **0%** |
| direct baseline | 1.25% |
| gate | **FAIL** |

**Interpretation.** The model has no arithmetic semantics to rank with. It
preferred expressions like `(a + b) * 0`, `a + b + c`, or `(a + b) * c` over
the correct `a - b` or `a + b - c`. The gold expression was always available;
the model simply could not recognize it.

This closes the zero-shot tool-use line at the 150M checkpoint: N1 could not
generate the format, N2 learned the format but not the grammar, N3b could not
rank the correct expression. Tool use at 150M needs a trained tool-use model
or a larger base, not just a calculator attached to the base.

**Base unchanged.** CPU-only; no training; no weight changes. Artifacts:
`evals/N3b_metrics.json`, `evals/N3b_results.json`.

## N4 smoke — in-model math, four templates (2026-11-30)

**Question:** can the 150M learn to answer arithmetic word problems directly,
from its own weights, with no calculator or parser?

- Continued the clean 150M on **10M tokens** of procedural arithmetic
  chain-of-thought from four training templates.
- 305 update steps, final training loss **0.18**.
- Held-out loss on two unseen templates: **3.47** (bpB 1.55).
- Direct generation on 10 held-out problems: **format 100%**, accuracy **10%**
  (1/10).

**Failure modes in the raw generations.**

- It hallucinates the object: "Hugo starts with 66 **pencils**" for a sticker
  problem.
- It collapses two-step problems to the last operation: for "66 stickers, buys
  9 more, then gives away 1", it computes `66 - 1 = 65` and drops the `+9`.
- It maps "How many more coins does Eli have?" to addition (`57 + 24 = 81`)
  instead of subtraction.
- After `The answer is X.` it keeps generating new `Q:`/`A:` pairs.

**Interpretation.** 10M tokens on four templates teach the **format** and the
simple `+`/`-` surface pattern, but not the **semantics** of held-out wording.
The model memorizes the training templates; it does not learn the operation
mapping. This is a data-diversity failure, not a calculator failure.

**Scale-up built the same day.** `kalia-lm/kalia-n4-data` now has a **900M-token
v2 corpus** across 27 compositional math/code families, plus a 10M-token
held-out val split and 600 held-out eval problems. Train/eval splits hold out
verbs and question phrasings, so the next run tests surface generalization.

**Next.** N4 1B: 900M diverse math/code + 10% replay from the original 2.4B
corpus, starting from the clean 150M. Runs after the Dec 5 GPU refresh. Base
stays frozen; this is a separate run.

## N4 diverse-10M pilots — inconclusive budget failures (2026-12-01)

Two attempts to test whether v2 diversity fixes the four-template failure, using
the last **0.35h** of GPU quota.

| run | steps | tokens | format | accuracy | setup |
|---|---:|---:|---:|---:|---|
| first | 89 | 2.9M | 0% | 0% | grad-accum 8, HF downloads |
| fast | 5 | 2.6M | 0% | 0% | grad-accum 128, mounted data |

The four-template smoke needed **10M tokens** to learn the answer format; both
diverse runs are far below that threshold. The 0% is a **token-budget failure**,
not evidence against the v2 data. Short-run throughput was only ~7–8k tokens/s;
the real 1B pilot uses 6-hour sessions and the full 30h weekly quota.

The TPU/XLA smoke is now queued as the only pre-Dec-5 compute path. If it
passes, run the 1B pilot on TPU; otherwise wait for the Dec 5 GPU refresh.
