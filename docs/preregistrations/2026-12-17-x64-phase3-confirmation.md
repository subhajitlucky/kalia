# Phase 3 · fresh confirmation protocol · frozen 17 December 2026

**Scope.** Confirm or reject the Phase 2 curriculum mixture at 5e-6 against plain pilot V2 at 5e-6, starting from frozen original X64. No bulk training, architecture change, instruction tuning or release. One bounded private Kaggle GPU job after the fresh confirmation set is built, audited and reviewed. If confirmation fails, retain original X64 and stop.

## Fresh confirmation set

Built on private Kaggle CPU only by `tools/phase3_build.py`. The private output contains questions, answers, English passages and the exclusion index; the repository records the manifest, hashes and protocol only.

- **Two independent construction draws** from the Phase 1C generators A–H with new seed ranges outside all Phase 1C training/dev seeds. Each draw supplies **12 pairs per stream** (24 prompts per stream), so each stream has 48 prompts / 24 pairs and the suite has **384 prompts / 192 pairs**.
- Each pair uses two fresh records from the same stream and method with different canonical answers. Every prompt uses the fixed format `Question: {question}\nAnswer:`. Exact normalized-question hashes are checked against all Phase 1C train and dev records; 13-token windows are checked against prior training and evaluation references (books, math, Lean, exact English, mixed E–R, pilot V2, Phase 1 references and prior development splits). New confirmation windows are recorded in `phase3-refs.bin` for future data-build exclusion.
- **Fresh English retention set:** 500 new WikiText-103 raw test paragraphs, each a distinct 96-token prefix after EOS, selected with a new seed from the pinned `Salesforce/wikitext` revision and excluded against the prior references and Phase 1 windows.
- **Shortcut baselines** computed from the questions alone: copy first integer, copy last integer, majority answer over the whole suite and oracle majority per stream. **Input-sensitivity pairs:** report prediction-flip rate, both-correct pairs and paired exact accuracy.
- **Review/audit:** render 40 sampled prompts per stream for review, validate every pair/record and answer rule with an independent audit kernel, and verify all file hashes before any model is loaded. No scoring until the audit passes.

Known limitation: these are fresh seeds, operands, combinations and prompt records from the same eight procedural template families as Phase 1C training; this is not an out-of-template transfer test.

## Confirmation run

- Load original X64 and run plain pilot V2 and the 25%-procedural-replacement curriculum mixture at **5e-6** for **201 steps × 8,192 tokens** with the same optimizer, schedule, batch, step checks, rollback guards and checkpoint-reload verification as Phase 2. Reset both arms to original X64; keep all base weights/checkpoints private and frozen.
- Score original X64 and both final arms on the exact same fresh question and English digests in one script. Report every rollback and final checkpoint. Generation is greedy, at most 48 tokens or EOS/newline; normalize the first line by trimming, casefolding and collapsing whitespace, and strip one terminal period. Exact match is required; extra words score zero. Teacher-forced answer NLL is reported separately.
- English retention is mean nats/token over all 48,000 targets, equal weighting per passage. No combined accuracy across unlike tasks.

## Frozen decision rule

A candidate can be promoted to a longer-confirmation preparation only if all of the following hold.

1. **Retention.** Any promoted arm completes all 201 steps with English-loss increase **≤0.03 nats/token** versus original X64 and mean mixed-dev loss not worse than original X64; the plain comparison arm must also complete within the English guard. Otherwise retain X64 and do not extend.
2. **Primary generated-answer gate (one route may qualify).**
   - Accuracy route: pooled exact generated-answer accuracy improves by **≥5 percentage points** over plain, with paired 95% bootstrap lower bound above zero (10,000 stratified pair resamples, seed 6300).
   - Likelihood route: mean teacher-forced answer NLL improves by **≥0.10 nats/token** vs plain with paired 95% bootstrap upper bound below zero, and pooled exact accuracy is no worse than plain by more than 2 percentage points.
3. **Per-stream guard.** Under the qualifying route, the curriculum arm is better on **≥6 of 8 streams** and no stream is worse than plain by more than 0.03 (answer NLL for the likelihood route; accuracy for the accuracy route).
4. **Shortcut and sensitivity guard.** Curriculum pooled exact accuracy must exceed the best simple shortcut baseline, and its pair-flip rate must not fall below plain by more than 5 percentage points.

Report all arms, rollbacks, baselines, per-stream metrics, intervals and raw generated answers. These are fresh development-confirmation diagnostics, not a release or proof of reasoning. If the rule passes, the next step is only to prepare a longer continuation protocol; if it fails or is inconclusive, retain original X64 and stop.
