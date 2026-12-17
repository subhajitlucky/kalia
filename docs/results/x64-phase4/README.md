# Phase 4 · direct-answer / answer-masked fix · 17 December 2026

**Frozen rule failed again. Retain original X64 and stop; no longer continuation, architecture change, bulk training or release.** [Protocol](../../preregistrations/2026-12-17-x64-phase4-direct-answer.md) · [Manifest](manifest.json) · [Audit](audit.json) · [GPU report](report.json) · [GPU kernel metadata](gpu-kernel.json)

## Diagnostic that motivated the fix

Zero-GPU private Kaggle CPU diagnostic (`tools/phase3_diag.py`, output [diag.json](../x64-phase3/diag.json)) loaded the saved Phase 3 checkpoints and scored the first token on all 384 prompts. All 88/384 empty curriculum generations stopped immediately on the **newline token** (0 EOS); plain had none. Curriculum produced 42 identical-output pairs vs 12 for plain. This supported a direct-answer/answer-masked formatting fix rather than continuing the original recipe.

## Fresh Phase 4 set

- Private Kaggle CPU build `subhajitlucky/kalia-x64-phase4-data` version 3 completed in 274.5 s; independent audit `subhajitlucky/kalia-x64-phase4-audit` version 3 passed in 15.53 s.
- New seeds: question base `ord(stream)*10,000,000 + 300,000,000 + draw*10,000,000`, English seed 62318.
- **384 prompts / 192 pairs** (48 prompts / 24 pairs per stream A–H), 500 fresh WikiText-103 passages (48,000 targets), 40 review samples/stream, new `phase4-refs.bin` (50,345 windows).
- Exact normalized-question hashes disjoint from all 1,604,000 Phase 1C train/dev records and all 384 Phase 3 questions; 13-token windows disjoint from 43,245,110 prior training/non-procedural references. English windows disjoint from prior references including `phase3-refs.bin` and foundation training windows. Later non-overlapping 96-token prefixes were needed for 450 lines to reach 500 fresh passages after the first-prefix pool was exhausted.
- Frozen baselines: copy-first integer **19/384 (4.95%, best shortcut)**, copy-last 8/384, global majority 4/384, stream-oracle majority total 14/384; copy-last pair flip 168/192, both-correct 4/192.
- Same limitation: same eight procedural template families as training; fresh seeds, operands, combinations and exact records only.

## Training fix and result

Private Kaggle T4 kernel `subhajitlucky/kalia-x64-phase4-gpu` version 1 completed in **1,022.36 script seconds**. Original X64 remained frozen. Fixed arm used 16,040 existing Phase 1C training records regenerated from seeds into direct-answer `Question: q\nAnswer: y` + EOS, same 412,377-token pilot replacement quota and A–H weights, with loss masked to answer tokens and EOS (1,296,190 of 1,648,768 positions unmasked, including answer tokens). Plain arm was unchanged pilot V2 full text. Both arms ran 201 steps × 8,192 tokens at 5e-6 and reloaded checkpoints.

| Arm | Status | English | English Δ vs X64 | Mixed dev | Exact answers | Answer NLL | Empty | Pair flip | Both-correct |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Original X64 | baseline | 4.67794 | — | 3.29233 | 1/384 (0.26%) | 6.6705 | 0 | 162/192 (84.4%) | 0 |
| Plain 5e-6 | Completed | 4.68083 | +0.01909 | 2.96805 | 0/384 (0.00%) | 6.4385 | 0 | 181/192 (94.3%) | 0 |
| Fixed 5e-6 | Completed | 4.68291 | +0.00498 | 2.93802 | 16/384 (4.17%) | 5.2149 | 1 | 170/192 (88.5%) | 4 |

Paired bootstrap (10,000 stratified pair resamples, seed 6302):
- Exact-accuracy difference fixed − plain: **+4.17 points**, 95% interval **[+2.08, +6.51]**; better on 3/8 streams (A +14.58pp, B +14.58pp, G +4.17pp), ties on five.
- Answer-NLL improvement plain − fixed: **+1.2236 nats/token**, 95% interval **[+1.1289, +1.3201]**; better on 8/8 streams (0.4118 to 2.3976).

## Frozen-rule decision

Retention passed (both arms within English guard, fixed mixed dev below X64, checkpoint reload passed). Anti-collapse passed: empty outputs fell from Phase 3's 88 to **1/384 (0.26%)**, within the 5% cap. The fix removed the empty-newline collapse, but the rule still failed:
- **Accuracy route failed:** +4.17 points is below the 5-point bar and only 3/8 streams were strictly better (required 6/8).
- **Likelihood route failed:** NLL improved strongly with all streams positive, but fixed failed the sensitivity guard: pair-flip rate 88.5% vs plain 94.3% (5.7-point drop, above the 5-point allowance), with 22 identical-output pairs (21 nonempty) vs plain 11, and dominant repeated outputs such as `4` (24 prompts). It also fell below the best shortcut baseline: 16/384 (4.17%) vs copy-first 19/384 (4.95%). Accuracy was not worse than plain, but both guard conditions are required.

**Decision: promote = false. Retain original X64 and stop.** The direct-answer/masking change fixed one collapse symptom but produced a new repeated-answer mode and did not clear the predeclared accuracy or shortcut/sensitivity gates. No further scaling, architecture change, instruction tuning or release.
