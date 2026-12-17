# Phase 3 · fresh confirmation · 17 December 2026

**Fresh set built and audited on private Kaggle CPU. Bounded GPU confirmation run completed; frozen rule did not pass. Retain original X64 and stop.** [Frozen protocol](../../preregistrations/2026-12-17-x64-phase3-confirmation.md) · [Manifest](manifest.json) · [Audit result](audit.json) · [GPU report](report.json) · [GPU kernel metadata](gpu-kernel.json)

- Private build kernel `subhajitlucky/kalia-x64-confirmation-data` version 4 completed in 59.4 s.
- Independent audit kernel `subhajitlucky/kalia-x64-confirmation-audit` version 3 passed in 14.56 s.
- Private GPU kernel `subhajitlucky/kalia-x64-confirmation-gpu` version 1 completed in **1,045.99 script seconds** on Tesla T4. Raw generated answers remain in private Kaggle output (`private-results.jsonl`, SHA-256 `c0cdb8614f8e8b4c0ab6177ef7f2a7aeacba15fd51e84ff7406b67c2fb00f17a`).

## Fresh confirmation set

- Two fresh draws from Phase 1C generators A–H: 12 pairs per stream per draw → **384 prompts / 192 pairs** (48 prompts / 24 pairs per stream, all 46 methods). Each pair uses one method with two distinct answers.
- Exact normalized-question hashes are disjoint from all 1,604,000 Phase 1C train/dev records; token windows are disjoint from 43,245,110 prior training/evaluation reference windows. New confirmation windows are frozen in `phase3-refs.bin` (50,396 windows).
- **500 fresh WikiText-103 test prefixes** of 96 tokens (48,000 targets), new selection seed, disjoint from prior references and checked against foundation training windows.
- 40 review samples per stream in private output. Independent audit checked hashes, replays, pair constraints, all answer rules, question disjointness, English windows, reference index, baselines and review files: **passed**.
- Baselines: copy-first integer 14/384, copy-last 12/384, global majority 4/384; oracle per-stream majority 15/384 (best shortcut = 3.906%); copy-last pair flip 172/192, both-correct 4/192.

Known limitation: same eight procedural template families as Phase 1C training; fresh seeds, operands, combinations and exact records only, not out-of-template transfer.

## Confirmation run

Original X64 stayed frozen. Both arms ran 201 steps × 8,192 tokens at 5e-6 with the same guards and reload verification as Phase 2. Fresh English baseline 4.53790; mixed eight-stream dev baseline 3.29233.

| Arm | Status | English | English Δ vs X64 | Mixed dev | Exact answers | Answer NLL | Pair flip | Both-correct pairs |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Original X64 | baseline | 4.53790 | — | 3.29233 | 1/384 (0.26%) | 6.7121 | 173/192 (90.1%) | 0 |
| Plain 5e-6 | Completed | 4.55136 | +0.01346 | 2.96806 | 0/384 (0.00%) | 6.4558 | 180/192 (93.8%) | 0 |
| Curriculum 5e-6 | Completed | 4.56185 | +0.02395 | 2.54423 | 17/384 (4.43%) | 5.4901 | 150/192 (78.1%) | 4 |

Curriculum exact answers were A 8/48, B 4/48, E 1/48, G 4/48 and zero in C, D, F and H. Plain had zero in every stream; X64 got one A item. Both arms reloaded their saved checkpoints and stayed within the +0.03 English guard and below original X64 mixed dev loss.

Paired bootstrap (10,000 stratified pair resamples, seed 6300):
- Exact-accuracy difference curriculum minus plain: **+4.43 percentage points**, 95% interval **[+2.34, +7.03]**; better on 4/8 streams, tied 0 on the other four, none worse.
- Answer-NLL improvement plain minus curriculum: **+0.9657 nats/token**, 95% interval **[+0.8917, +1.0415]**; improved all 8/8 streams (0.3217 to 2.2981).

## Frozen-rule decision

**Do not promote; retain original X64 and stop.** Retention, paired-NLL strength, per-stream NLL guard and shortcut guard passed. Promotion failed on both routes:
- **Accuracy route failed:** +4.43 points is below the predeclared +5-point bar, and only 4/8 streams were strictly better (requirement ≥6/8).
- **Likelihood route failed:** the sensitivity guard failed — curriculum pair-flip rate was **78.1% vs plain 93.8%**, a 15.6-point drop (allowed ≤5 points). It produced 88 empty outputs and 42 identical-output pairs (plain: 0 empty, 12 identical pairs), so lower answer NLL partly reflects collapse onto repeated or empty responses.

No longer-continuation preparation, architecture change, bulk training or release. Original X64 remains the frozen baseline.
