# Phase 2 · controlled X64 GPU pilot · 17 December 2026

**Completed on private Kaggle Tesla T4, kernel version 2, 1,470.15 script seconds.** Version 1 failed in the post-rollback checkpoint verifier after finishing the first plain 1e-5 arm; that partial result is preserved as `v1-failure.json`. The verifier was fixed to load the saved checkpoint before comparing states, and the rerun reproduced the same plain 1e-5 numbers. Original X64 stayed frozen; no release or long training.

- [Training manifest and per-step scores](training.json) · [Failed v1](v1-failure.json) · [Kernel metadata](kernel.json) · [GPU script](../../../tools/phase2_gpu.py) · [Packaging script](../../../tools/package_phase2.sh) · [Frozen protocol](../../../KALIA_PLAN.md#phase-2--controlled-gpu-continuation-prepared--16-december-2026)
- Probe arrays: `original.npy`, `plain10.npy`, `curriculum10.npy`, `plain05.npy`, `curriculum05.npy`.
- Replacement stream: plain pilot V2 records with 412,377 tokens drawn from procedural sources and replaced by Phase 1C streams A–H at weights 12/10/32/10/10/10/8/8. Each arm trained 201 steps × 8,192 tokens = 1,646,592 tokens from the original X64 checkpoint.

## Results

Original X64 baseline: English 4.50715 nats/token; eight-stream development loss 3.29233; probe rank 636/2,500, correct integer starts 11/2,500, gold NLL 6.19887. English guard allows +0.03 over baseline.

| Arm | Learning rate | Status | Last check | Saved step | English Δ at last check | Dev loss at last check | Saved dev loss | Probe rank / top-1 |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| plain | 1e-5 | Rollback at step 201 | 201 (saved 128) | 128 | +0.04295 | 2.97538 | 2.98185 | 646 / 24 |
| curriculum | 1e-5 | Rollback at step 128 | 128 (saved 64) | 64 | +0.03864 | 2.48408 | 2.67889 | 644 / 36 |
| plain | 5e-6 | Completed | 201 | 201 | +0.01340 | 2.96805 | 2.96805 | 645 / 24 |
| curriculum | 5e-6 | Completed | 201 | 201 | +0.02483 | 2.54422 | 2.54422 | 631 / 49 |

Probe rows for the two rollback arms are from their saved checkpoints (steps 128 and 64) because the rollback checkpoints were restored before probing. Both 1e-5 arms crossed the +0.03 English-loss guard. The 5e-6 retention fallback completed both arms within the guard.

## Frozen-rule decision

The 5e-6 pair met the predeclared comparison rule: curriculum final dev loss was **0.42383 nats/token below plain** (2.54422 vs 2.96805), lower on **8 of 8 streams** (improvements 0.2732 to 0.7359 nats/token; none worse), and both arms stayed within the English guard and below the original X64 dev loss. Promote the curriculum mixture at 5e-6 to a later confirmation comparison. No 1e-5 candidate qualifies. The probe changes are descriptive only and do not establish reasoning gains.

The 1e-5 failure differs from Step 4, where 1e-5 passed a 32-step screen; here 201 steps drifted past the English guard on pilot-only data, so the lower 5e-6 rate was necessary. This pilot used one construction seed (62201), one run per arm and only 1.65M tokens per arm; the evaluation streams are in-domain procedural development data and the probe suite was already used in Phase 1. It does not validate a longer schedule, fresh confirmation prompts, out-of-domain transfer or architecture changes. Reserve fresh prompts/seeds and repeat matched confirmation before extending.
