# Phase 4 · direct-answer / answer-masked fix · frozen 17 December 2026

**Status.** Phase 3 stopped the scaling path. Phase 3 diagnostics showed 88/384 curriculum outputs stopped immediately on the newline token (no EOS), causing empty outputs and reduced pair-flip sensitivity. This is a new, bounded pre-registered confirmation test of one targeted recipe fix. No bulk training, architecture change, instruction tuning or release.

## New fresh confirmation set

Built on private Kaggle CPU by `tools/phase4_build.py`:

- Two independent new draws from Phase 1C generators A–H with seed bases `ord(stream)*10,000,000 + 300,000,000 + 10,000,000*draw`, outside Phase 1C and Phase 3 ranges.
- Same structure as Phase 3: **384 prompts / 192 pairs** (12 pairs per stream per draw), fixed `Question: {question}\nAnswer:` prompt, exact normalized-question hash disjoint from all 1,604,000 Phase 1C train/dev records and all 384 Phase 3 questions, and 13-token windows disjoint from prior training and non-procedural evaluation references (43,245,110 windows). Prior procedural questions are screened by exact normalized-question hash rather than 13-token windows, because shared fixed template phrases longer than 13 tokens would reject whole method families rather than duplicate records.
- **500 new WikiText-103 test passages** (96 tokens each, 48,000 targets), selection seed 62318, using the first unused 96-token prefix per line and then later non-overlapping 96-token prefixes if the first-prefix pool is exhausted; 13-token windows disjoint from prior references including `phase3-refs.bin` and foundation training windows.
- New `phase4-refs.bin` exclusion index; 40 review samples per stream. Independent Kaggle CPU audit must pass before any scoring.
- Same limitation as Phase 3: same eight procedural template families; fresh seeds, operands, combinations and exact records only.

## Training fix

Starting from frozen original X64, run **plain pilot V2 at 5e-6** and the **fixed curriculum mixture at 5e-6**, each 201 steps × 8,192 tokens with the same optimizer, schedule, batch, guards, checkpoint save/reload verification as Phase 2/3.

- The plain arm is unchanged Phase 2/3 pilot V2 full text (expected stream hash `757899…`).
- The fixed arm uses the same pilot common records and replacement weights A–H `12/10/32/10/10/10/8/8` and the same replaced-token quota as Phase 2 (`412,377` tokens), but each inserted Phase 1C training record is regenerated from its recorded seed and rendered **only** as `Question: {q}\nAnswer: {y}` plus EOS, with no explanation, no alternative styles and no work lines. Record seeds are deterministic earliest Phase 1C training records per stream until direct-answer token need; qhash and method are checked against the Phase 1C train JSONL.
- Loss on inserted direct-answer records is **masked to answer tokens and EOS**; question/prefix tokens are context only. Pilot/common tokens keep full next-token loss. Same shuffling, insertion, truncation to 1,648,768 tokens and step budget as Phase 2.

## Frozen scoring and decision rule

Score original X64 and both final arms on the new Phase 4 prompts and English passages. Greedy generation is capped at 48 tokens with EOS/newline stops; normalize by trimming/casefolding/collapsing whitespace and stripping one terminal period; exact match required. Report teacher-forced answer NLL, per-stream scores, shortcuts (copy-first/last integer, majority), paired bootstrap intervals (10,000 stratified pair resamples, seed 6302), empty-response rate and pair-flip/both-correct diagnostics.

Promotion to a longer-continuation preparation requires all gates:

1. **Retention:** both arms complete all 201 steps with English-loss increase ≤0.03 vs X64 and mixed-dev loss not worse than X64; both reload checkpoints.
2. **Anti-collapse:** fixed arm has **≤5% empty normalized generations** (plain guard reported), and pair-flip rate is not below plain by more than 5 percentage points.
3. **Primary route — one may qualify:**
   - Accuracy: exact generated-answer accuracy improves ≥5 percentage points vs plain with paired 95% bootstrap lower bound above zero.
   - Likelihood: teacher-forced answer NLL improves ≥0.10 nats/token vs plain with paired 95% bootstrap upper bound below zero, and exact accuracy is no worse than plain by more than 2 percentage points.
4. **Per-stream:** under the qualifying route the fixed arm is better on ≥6 of 8 streams and no stream is worse by more than 0.03.
5. **Shortcut:** fixed pooled exact accuracy exceeds the best simple shortcut baseline.

If all pass, promote only to preparing a longer confirmation; no automatic long run. If any fail, retain original X64 and stop. Report all arms, rollbacks, baselines, intervals, empty/identical outputs and raw answers in private Kaggle output.
