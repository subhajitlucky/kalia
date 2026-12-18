# Kalia · one foundation, four weeks

**18 December 2026 · Step 5 · Phase 1C audited; Phase 2 fallback passed; Phase 3/4 confirmations failed; Kalia-Advanced-v1 continuation failed confirmation; corrected nine-task benchmark completed: v0.3.1 0.4258, X64 0.4435, Advanced-v1 0.4310. v0.3.1 remains public, X64 remains best private research checkpoint, Advanced-v1 not promoted. Close the 150M free-tier training line; training paused.** [Corrected nine-task report](docs/results/corrected-9task/README.md) · [Advanced-v1 result](docs/plans/2026-12-17-kalia-advanced-v1.md) · [Evaluation](docs/results/kalia-advanced-v1/eval.json)

## Assets worth preserving

| Family | Checkpoints | Decision |
|---|---|---|
| X64 · 147,803,904 parameters, 38 × 512, GPT-2 IDs | X64 after 2,517,106,688 continuation tokens, X65 chat, N4 math, N4 equation edit | Keep X64 intact. Test specialist changes against it. |
| Wide · 150,272,640 parameters, 24 × 640, K-Tok | Early pilot, Wiki103 after 256,704,512 total tokens, instruction-tuned descendant | Retain the [75/25 merge](docs/results/wide-research/active.json) as challenger. Avoid averaging an early ancestor back in. |
| Deep · 150,635,008 parameters, 32 × 512 | 3,276,800-token pilot | Archive as architecture evidence. |

These are eight historical files across three designs. The Wide merge is a derived checkpoint. Different token IDs, hidden widths and block layouts preclude direct averaging across families. Preserve the input weights. Train one selected foundation.

## Step 1 · X64 merge screen

Private Kaggle CPU evaluation. Freeze the rules below before submitting. No gradient steps, no school final exam. Verify four SHA-256 digests, configuration, keys, finite values, shapes, tied embeddings, parent step and equation edit scope. Reject any mismatch. The chat and math training scripts document the X64 origin. The two-matrix comparison directly checks the equation delta.

Let B be X64, C be X65, M be N4 and E be the equation specialist. Build B + a(C−B) + b(M−B) + c(E−M). Subtracting M once isolates the final edit. Compare B with these three candidates in FP32.

| Candidate | a | b | c |
|---|---:|---:|---:|
| Conservative | 0.125 | 0.125 | 0.0625 |
| Balanced | 0.25 | 0.25 | 0.125 |
| Math emphasis | 0.25 | 0.50 | 0.25 |

Use 20 fixed WikiText validation windows of 128 predictions, 20 existing short QA references, 64 arithmetic completions with operands and operation supplied, and 20 groups of four role and wording changes. All are development checks. Reference loss measures likelihood, not free response correctness. A binary sign choice is not a complete solution. One QA example moves accuracy by five points. Report raw results, not a significance claim.

Require mean WikiText loss at most 0.03 nats above X64, QA and arithmetic answer losses each no worse than base +0.05, an improvement of at least 0.10 on one, and no decline in groups with all four signs correct. Among eligible candidates select the largest mean reduction across QA and arithmetic, breaking ties by lower WikiText loss. Save only the winner as an inference checkpoint and verify reload. Otherwise retain X64. No promotion on this screen.

## Step 1 result · keep the candidate private

[Private Kaggle CPU run](https://www.kaggle.com/code/subhajitlucky/kalia-x64-consolidate/versions/1) completed on 12 December without using GPU quota. All four pinned hashes matched. The equation specialist differed from N4 only in the final attention QKV and output projections. The original N4 job's error status did not prevent verification of its saved weights.

| Candidate | WikiText loss ↓ | QA loss ↓ | Arithmetic loss ↓ | Correct signs | All four correct |
|---|---:|---:|---:|---:|---:|
| Original X64 | 4.2158 | 8.8437 | 6.2067 | 40/80 | 0/20 |
| Conservative | 4.1953 | 8.6616 | 5.6125 | 40/80 | 0/20 |
| Balanced | 4.1969 | 8.4992 | 5.2174 | 42/80 | 0/20 |
| **Math emphasis** | **4.2450** | **8.5650** | **4.6944** | **39/80** | **0/20** |

All three cleared the point-estimate thresholds. The selected blend is equivalent to 25% each of X64, X65, N4 and the equation checkpoint. The Kaggle job saved and reloaded only this candidate, checking every tensor. SHA-256 of x64-merged.pt is `b9a5a8b628ad78ddd6186878430c76a4ee520434b452559a9123c2dc7d515213`.

Arithmetic reference loss improved on 63/64 items. The candidate passed the WikiText guard by just 0.0008 nats. Sign accuracy fell by one item. The balanced alternative scored better on QA, signs and language retention. The screen selected on these same examples, so confirm independently before choosing a foundation. Exploratory paired bootstrap intervals for candidate minus X64 (10,000 resamples per task, seed 1414) are WikiText +0.0292 [0.0041, 0.0563], QA −0.2787 [−0.5927, 0.0828] and arithmetic −1.5123 [−1.6938, −1.3278]. They describe item variation and omit selection and seed uncertainty.

[Raw scores](docs/results/x64-consolidation/screen.json) · [Merge code](tools/x64_consolidate.py) · [Independent score verifier](tools/verify_x64_screen.py). Recompute with `python tools/verify_x64_screen.py docs/results/x64-consolidation/screen.json`. No new pretraining, architecture change or release in this stage.

## Steps after the screen

| Order | GPU quota ceiling | Work and decision |
|---|---:|---|
| 1–2 | 6 h | Count the prior 0.5 h merge reservation here. Compare original X64, any eligible X64 merge and merged Wide on identical raw text using bits per UTF-8 byte, independent generated answers, worst task change, throughput and memory. Use paired intervals, pin revisions and correct token boundaries. If inconclusive, retain X64 as the mature baseline and seek fresh examples. |
| 3 | 14 h | Freeze one backbone. Screen learned middle-block recurrence, then conditional bigram memory separately. Require a second seed and matched elapsed time before combining wins. Reconfigure layer indices and dimensions for the winner. The existing prototype assumes Wide. Test adaptive exits or auxiliary future-token prediction only if cheaper tests justify them. Profile long contexts before KDA, MLA or sparse attention. |
| 4 | 6 h | Compare vetted mixtures and AdamW versus Muon one change at a time using time to the same held-out quality. Require improvements on fresh documents and check general-language retention. |
| 5 | 80 h | Continue from the winning weights in resumable sessions up to five hours. Preserve optimizer, schedule, data cursor, RNG and source hashes. Evaluate every session. Stop or roll back for nonfinite values, duplicate data, rising held-out loss or unacceptable task regression. Review after every additional 250M tokens. |
| 6 | 8 h | Human-authored instruction tuning with base retention checks. Isolate specialist updates. No teacher outputs, copied weights or distillation. |
| 7 | 6 h | Independent evaluation, generated answers and corrected nine-task comparison. Require the 46.8% general benchmark threshold and capability regression checks before considering release. Keep the public 58M model untouched. |

Maximum 120 free Kaggle GPU quota hours through 9 January 2027 at 18:32 IST. Check quota before each run. One private job at a time. Reserve the full timeout and log actual usage. Preserve recovery points. No obligation to spend unused time.

## Advanced-data acceptance

Prioritize university textbooks with worked derivations, mathematical proofs, technical manuals, high-quality code with explanations, scientific writing and clear long-form exposition. Screen source authority, rights, date, actual subject depth, formula rendering and code validity. Preserve author attribution. Exclude teacher imitation, advertisements, broken extraction, duplicate and near-duplicate passages. Hold out entire works or author groups before packing. Screen against development benchmarks and use a separate sealed evaluation process. Record version, licenses, digests, counts, tokenizer and rejections per shard.

Inspect at least 40 randomly sampled excerpts per source and require 36 substantive, coherent examples, no systematic corruption and no unresolved provenance issue. Validate sampled derivations or examples independently. Recheck samples after tokenization. Do not lower standards to fill the quota. A high education score alone failed our inspection. Both previous web selections were rejected. The [4.19M-token academic sample](docs/results/wide-research/academic.json) is for pilots only. Preprints vary in quality. Do not repeatedly replay them as the main corpus.

X64 inherited generated content from legacy v2b; Wide trained its tokenizer on v2b. Neither lineage should be advertised as wholly human-only. Keep any new training text independently audited. The 14 December clarification permits independently checked synthetic mathematics and excludes distillation.

## Step 2 · frozen comparison protocol, 12 December

Compare original X64, the selected X64 consolidation and the 75/25 Wide merge in separate FP32 processes on the same four-thread Kaggle CPU host. One private job, 90 minutes maximum, zero GPU hours. No training. Preserve the automation pause. [Source and pinned hashes](tools/foundation_eval.py) · [probe generator](tools/foundation_tasks.py).

- Use 128 long WikiText-103 test paragraphs sampled at even intervals on the pinned Salesforce revision from Step 1, and the second 128 academic development abstracts that were withheld from Wide merge selection. Take at most 512 characters through a space boundary. Decode original academic prefixes back to text. Verify identical round trips per tokenizer. Include all target bytes, with one EOS as context and no scored EOS. Primary loss is total negative log2 probability divided by total UTF-8 bytes, equal domain weighting. Report changes and both domains separately.
- Greedy cached generation, 12 tokens maximum or EOS. Score the first nonempty line against fixed acceptable answers, ignoring case and terminal punctuation. Each task has 32 examples. Report arithmetic, comparison word problems, contextual reading, factual recall and instruction following individually. Zero credit for extra words on the answer line. Prompts are independently assembled for this screen. Common facts or underlying source text may overlap historical training. The school final remains sealed.
- Pair documents and prompts by identity for 10,000 stratified bootstrap draws, seed 2512. Report 95% percentile intervals. Use 97.5% intervals for the two primary comparisons with X64 to limit multiple-comparison error. At 25% discordance, 160 questions detect roughly 12 percentage points at 80% power. Treat small differences cautiously.
- A challenger qualifies for foundation review if it reduces mean bits per byte by at least 0.02 with the primary interval below zero, neither domain worsens by more than 0.03, overall exact answers decline by at most 2 percentage points, and no task falls by more than 2/32. Alternatively require at least 5 points more overall accuracy with the primary interval above zero, at most +0.01 mean bits per byte and the same domain and individual task guards. Compare any two qualifying challengers directly. If evidence is inconclusive, keep X64 as reference pending fresh evidence. No release decision.
- Report timed text-scoring bytes/sec, median of three warmed batches of four × 16 generated tokens including 64-token prefill, and peak process RSS including load. CPU throughput is indicative only. Different tokenizers require different token counts. These metrics describe checkpoints and do not isolate architecture effects.

## Step 2 result · retain original X64 as the reference

[Private Kaggle CPU run](https://www.kaggle.com/code/subhajitlucky/kalia-foundation-screen/versions/1) completed on 12 December. All 256 passage identities, byte counts, checkpoint hashes and 160 prompt/answer keys per model checked. Neither challenger met the predeclared conditions. No weights changed. No GPU quota used.

| Checkpoint | WikiText ↓ | Academic ↓ | Mean bits/byte ↓ | Strict answers | Text bytes/s | Generated tokens/s | Peak RSS MiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Original X64** | 1.3872 | 1.1876 | **1.2874** | 0/160 | 1,078 | 28.23 | 2,155 |
| X64 consolidation | 1.3944 | **1.1858** | 1.2901 | 0/160 | 1,060 | 28.05 | 1,579 |
| Wide merge | **1.1815** | 1.9738 | 1.5776 | 0/160 | **1,101** | **35.24** | **1,480** |

- **X64 consolidation.** Mean change versus original +0.0027 bits/byte, paired 97.5% interval [+0.0001, +0.0053]. Its slight academic gain was inconclusive. WikiText worsened by 0.0072. The Step 1 arithmetic likelihood gain did not translate into correct short answers in this test.
- **Wide merge.** Mean change +0.2902 [+0.2599, +0.3220]. It improved WikiText by 0.2057 but worsened academic prose by 0.7862, the largest domain regression. WikiText was its pretraining domain. Wide generated about 25% more native tokens per second but scored only about 2% more UTF-8 bytes per second. Memory includes checkpoint loading, including training state in original X64. These figures do not predict steady-state deployment memory.
- **Generation limitation.** All three got 0/32 on each task. No task separated the models under strict grading. The 12-token limit and exact-line rule are too restrictive to estimate general answer quality. For instance, original X64 answered the Spain question with a correct sentence containing Madrid, which the one-answer rule rejected. The consolidated model began 31/32 reading responses with the same step-by-step preamble. In a separate diagnostic, none emitted the expected standalone number on any of 64 arithmetic and comparison prompts within the cap. The zero-score bootstrap cannot quantify unseen success rates. Do not interpret it as proof of equal ability.
- **Decision.** Preserve original X64 and both merges. Use original X64 as the provisional baseline for Step 3. Before a long training commitment, repeat generation with fresh prompts, explicit answer formatting, enough space for reasoning, and independent grading. Check historical corpus overlap. This is a narrow development comparison of differently trained checkpoints, not a causal test of depth or of general intelligence.

[Per-item scores and intervals](docs/results/foundation-screen/summary.json) · [Original responses](docs/results/foundation-screen/original.json) · [Consolidated responses](docs/results/foundation-screen/consolidated.json) · [Wide responses](docs/results/foundation-screen/wide.json). Recompute with `python -m tools.score_foundation docs/results/foundation-screen` from the repository root. Steps beyond the comparison remain paused.

## Step 3 · X64 frozen-backbone protocol, 12 December 2026

Select original X64 (38 layers × 512, 147,803,904 frozen parameters) based on Step 2. Check its hash, step, and token count. Keep this research selection separate from any release. Run sequentially on the same Kaggle host with FP32 and no updates to the backbone. Verify exact initial logits, prefix causality, finite gradients, saved delta round trips, and bitwise equality of all base tensors at the end.

1. Reapply blocks 11–28 once after block 28. Mix the difference with 512 learned per-channel tanh gates initialized to zero. This tests fixed recurrence, not adaptive halting.
2. Independently test a 131,072 × 64 hashed previous/current-token table projected to width 512 with a zero-initialized readout. Only 8,421,376 new parameters train. No future token enters the key. No hidden state crosses documents.

Use only the pilot-approved pre-2022 academic shard. Decode K-Tok documents and re-encode in GPT-2 IDs, one EOS plus the first 256 tokens of each eligible document. Both screens use the same 512 documents, seed 1415, AdamW 0.001, 128 updates of four documents (131,072 predictions). This is a short viability screen. At historical full-training throughput of ~8,600 tokens/sec this token count would take ~15 seconds, but FP32, smaller batches and frozen layers change the rate. Reserve one hour for setup, both runs and any replications, well inside the 14-hour limit.

Compare enabled versus bypassed on 128 academic groups and 32 WikiText validation windows, each 128 targets. Require academic loss reduction ≥0.005 nats/token and paired 95% bootstrap lower bound above zero (10,000 draws, run seed), WikiText increase ≤0.03, and median forward time ratio ≤1.70 across five alternating measurements after warmup. At paired SD 0.04, 128 groups detect about 0.010 at 80% power. Results are development diagnostics. Both splits have appeared in prior evaluations. Neither establishes improved reasoning.

Only passing modules earn seed 1416 on disjoint documents and the other validation halves. Limit replication to the shorter first-run training time, allowing one update of overshoot or a 256-step safety cap. Do not combine modules without both passing again at matched time. No adaptive exits, MTP or attention conversion without supporting evidence. Preserve failed and null results. No main pretraining, automation or publication.

## Step 3 result · keep the optional loop, reject the memory configuration

[Private Kaggle run](https://www.kaggle.com/code/subhajitlucky/kalia-x64-retrofit-cpu/versions/1) completed 12 December 2026. The T4 request remained queued and was withdrawn before execution. The identical source ran on Kaggle CPU with a two-hour safety cap. Zero GPU hours used. All 147,803,904 original parameters and buffers matched their initial values exactly. Both modules passed initial-logit equivalence and prefix-causality checks.

| Module and seed | Academic loss off → on | Reduction and paired 95% interval | WikiText off → on | CPU forward time | Decision |
|---|---|---|---|---:|---|
| Loop 1415 | 3.9180 → 3.8514 | 0.0666 [0.0632, 0.0701] | 4.6302 → 4.6259 | 1.390× | Pass |
| Memory 1415 | 3.9180 → 5.0556 | −1.1376 [−1.1803, −1.0953] | 4.6302 → 6.0009 | 1.023× | Reject |
| Loop 1416 | 3.9600 → 3.8903 | 0.0696 [0.0655, 0.0738] | 4.5299 → 4.5257 | 1.403× | Replicated |

Loss is nats per predicted GPT-2 token. All 128 academic passages improved in each loop run. The WikiText reduction intervals include zero, so the data support retention only. The timing refers to batches of four 128-token inputs without a cache. Both loop fits ran 128 updates on different groups of 512 documents. The replication took 727.64 s against a 725.62 s budget, within one update of overshoot. The first memory fit took 897.26 s. No memory replication or combined run was warranted.

**Research configuration.** Use original X64 with the first independently confirmed loop design as an optional research path. The 512 scalars mix the repeated middle-block output channel by channel. The model applies 56 blocks per forward pass with 147,804,416 total parameters. This is a fixed additional pass. The replication is an independent delta, never add the two together. Treat seed 1415 as the default research delta to avoid selecting the best seed after seeing the results. Keep the unmodified bypass for comparison. No production or cache integration.

[Verified report](docs/results/x64-stage3/summary.json) · [Integrity](docs/results/x64-stage3/integrity.json) · [Architecture](tools/x64_architecture.py) · [Training](tools/x64_stage3.py) · [Loader](tools/load_x64_retrofit.py). Private local deltas are in `out/x64-stage3/` and also in the Kaggle output. Load only a verified delta with its matching JSON report and the original checkpoint on Kaggle. Recompute decisions with `python -m tools.verify_x64_stage3 docs/results/x64-stage3`.

**Limits and next decision.** The improvement applies to academic next-token prediction after brief domain-specific adaptation. The experiment did not measure generated reasoning, GPU cost, or whether a cheaper single-pass adapter could match the benefit. Compare the loop against a parameter-matched single-pass control on new material and longer generated answers before committing to the extra cost. Keep adaptive exits and auxiliary objectives deferred until that comparison. No major pretraining or Step 4 work started.

## Step 4 · registered pilot, 13 December 2026

**Scope.** Screen training choices on original X64 only. No Step 5 commitment. Reserve one hour of the six-hour allocation for the T4 job. Run sequential FP32 resets from the verified original checkpoint. No permanent changes to X64. The old throughput suggests 131,072 full-weight targets could take about 15 seconds of pure training on two T4s at the older large batch size. Small FP32 batches, Muon matrix operations, repeated checks and generation add unmeasured costs. Abort for failed integrity or nonfinite gradients.

**Sources.** The [Python 3.10.0 docs](https://github.com/python/cpython/tree/b494f5935c92951e75597bfe1c8b1f3112fec270/Doc) are technical prose under the bundled Python license. Extract explanatory paragraphs and normalize markup. Pair with previously unused CC BY 4.0 research titles and abstracts from the [academic pilot](docs/results/wide-research/academic.json), excluding all 1,536 eligible Step 3 documents. Each source supplies 384 training windows plus 32 calibration and 32 check windows, 128 GPT-2 targets each. Hold out whole documentation files and research records, grouping research by normalized leading author string where available. No claim of excluding all coauthors or old X64 pretraining overlap. Exclude 13-word matches to WikiText validation, Step 2 prompts and earlier accepted windows. Do not open the sealed exam. Preserve licenses and attribution in the private bundle. No code taken from the excerpts is run.

**Factorial design.** Two seeds (4111 and 4112), disjoint training draws, same evaluation windows. Reverse arm order for seed two. Compare 75% documentation/25% research to 25% documentation/75% research. Train all weights for 32 updates of 512 tokens per arm. Compare AdamW at 3e-5 against Muon at 0.001 for hidden matrices and the same AdamW for everything else. Betas 0.9/0.95, decay 0.1, norm clip 1. Matched tokens and fresh optimizer state. This compares two concrete recipes, not optimizers at their optimal learning rates.

**Decision.** Measure training time excluding validation to the first 8-step checkpoint with mean calibration loss at least 0.05 nats below the unchanged model, equally weighting both domains. A viable recipe must reach target on both draws, reduce mean final-check loss by ≥0.05 each time, and worsen neither individual domain nor WikiText by more than 0.03 per run. Require the paired 95% bootstrap lower bound on the seed-averaged check gain above zero (10,000 document draws within each domain, seed 4100). A paired SD of 0.1 gives roughly 0.035 nats detectable at 80% power over 64 items. Choose the fastest qualifying median time provisionally. Within 10% break ties by check loss. Report both seeds and failed runs. If none qualifies, do not scale.

**Recurrence control.** Fresh balanced documents, separate from the grid. Train only 512 controls for 32 matched steps per seed. Compare looping to multiplying the block-28 state by 1 + tanh(gate). Require ≥0.005 lower mean check loss than the scale control on both seeds, positive lower paired bound and ≤0.03 WikiText deterioration from original. Run original and both first-seed controls on the same 16 arithmetic and 16 role questions with an explicit final-answer cue, greedy generation up to 48 tokens and EOS or question boundary. Inspect raw answers independently. This is a small diagnostic. Do not infer reasoning gains or approve a long training run from this alone.

### Step 4 follow-up fixed before launch

All four recipes missed the WikiText limit. Retest the fastest mix to reach calibration (75% research, 25% documentation) at AdamW 3e-5, 1e-5 and 5e-6 on the same two training draws. Keep the exact decision above, requiring the WikiText limit on both the original windows and 32 new nonoverlapping windows. Use 64 new files and 64 new research records split equally for calibration and checking. Freeze all other settings. Report generated answers separately for every arm. No further search on these checks.

### Step 4 initial results

[Private T4 run](https://www.kaggle.com/code/subhajitlucky/kalia-x64-recipe-pilot/versions/2) · [raw measurements](docs/results/x64-stage4/pilot.json) · [scores](docs/results/x64-stage4/summary.json)

Every full-weight recipe met calibration at the first measurement (step 8). All four missed the WikiText limit at step 32. Timing includes optimization only. Gains are loss reductions in nats per token, reported in seed order. A positive WikiText increase means worse prediction.

| Majority source | Optimizer | Median seconds to target | Technical gain | WikiText increase |
|---|---|---:|---:|---:|
| Documentation | AdamW | 2.26 | 0.2069 / 0.2161 | 0.0878 / 0.0627 |
| Documentation | Muon hybrid | 6.00 | 0.2038 / 0.2116 | 0.0527 / 0.0355 |
| Research | AdamW | 1.98 | 0.2139 / 0.2254 | 0.0689 / 0.0514 |
| Research | Muon hybrid | 5.72 | 0.2136 / 0.2232 | 0.0439 / 0.0350 |

The loop improved on frozen X64 but had no reliable advantage over 512 single-pass scale parameters. Its additional gains were −0.00025 and +0.00004, paired 95% interval [−0.00138, +0.00115]. Training took 3.93 versus 3.14 seconds. Leave recurrence off. Original, scale and loop each produced zero parseable answers out of 32. This diagnostic cannot separate formatting failures from reasoning failures.

### Reproduction and scope

The [curation script](tools/step4_data.py) pins four input hashes. Review covered 40 training excerpts per source, including spot checks of Python examples. Retain this as pilot material only. The 384 documentation windows span 85 files and research windows span 384 papers. Some windows end mid-sentence. Abstracts alone cannot teach complete derivations. All 1,024 technical windows round-trip through GPT-2 and pass the 13-word overlap check. The 64 WikiText windows share no token positions. Lexical screening cannot establish semantic independence.

With pinned inputs in the private out/step4-data directory, run these commands from the project root. Packaging requires a new destination directory. Only Kaggle executes the model.

```sh
python -m tools.step4_data
python -m tools.step4_data --confirm
python -m tools.package_step4 /tmp/x64-grid
python -m tools.package_step4 /tmp/x64-check --confirm
python -m tools.score_step4 docs/results/x64-stage4/pilot.json
python -m tools.score_step4 docs/results/x64-stage4/confirm.json
```

The score arrays list documentation, research and WikiText, followed by original WikiText in the follow-up. Confidence intervals resample technical documents within domains while averaging the two draws. They do not capture uncertainty across future training seeds or domains.

**Queue recovery.** The private T4 follow-up stayed queued for over ten minutes with no output. Backed up and withdrew that submission. The [Kaggle CPU replacement](https://www.kaggle.com/code/subhajitlucky/kalia-x64-retention-cpu/versions/1) reached RUNNING using the same script, SHA-256 d37b38b46f4bf97f797a245e346fe50c6f0ada2f864e1a1ed461131626ba00bb. Compare times within the CPU run only. GPU throughput remains a separate question.

### Step 4 decision · 13 December 2026

[Completed Kaggle CPU run](https://www.kaggle.com/code/subhajitlucky/kalia-x64-retention-cpu/versions/1) · [raw results](docs/results/x64-stage4/confirm.json) · [verified scores](docs/results/x64-stage4/confirm-summary.json)

AdamW at **1e-5** wins under the registered rule. Both eligible rates first reached calibration at step 8 and their median training times were within 10% (43.51 and 43.65 seconds). The larger technical gain broke the tie. At 1e-5 the paired 95% interval for mean gain was [0.1677, 0.1965] nats per token. The table uses the worst regression across both seeds and both WikiText samples.

| Learning rate | Mean technical gain | Maximum WikiText increase | Decision |
|---|---:|---:|---|
| 3e-5 | 0.2130 | 0.0700 | Exceeds 0.0300 limit |
| 1e-5 | 0.1819 | 0.0182 | Selected |
| 5e-6 | 0.1528 | 0.0064 | Retention fallback |

All six runs produced zero parseable answers among 32 prompts each. No reasoning gain established. Each run used 16,384 training targets. The original weights were restored. No tuned checkpoint was exported.

**Step 5 readiness.** Prepare a fresh, audited training shard. Verify save and resume on a short continuation from original X64, including optimizer, schedule, RNG and cursor. Repeat retention checks at the intended batch size before longer sessions. The research-heavy pilot establishes a starting learning rate for that test. It does not validate an 80-hour schedule or a production corpus. No Step 5 job launched.

## Step 5A · first private textbook shard · 13 December 2026

**Decision.** Keep this as a small candidate for testing continuation. No training, upload, GPU use or schedule change. It does not meet the volume or subject coverage for extended pretraining. The Step 4 rate and 75% research mix have not been validated on textbooks. Do not replay these passages to fill a session.

| Pinned OpenStax source | Passages | GPT-2 text tokens |
|---|---:|---:|
| Astronomy 2e | 588 | 165,510 |
| University Physics 1–3 | 356 | 83,363 |
| Principles of Economics 3e | 506 | 154,084 |
| Introduction to Philosophy | 451 | 139,402 |
| Training total | 1,901 | 542,359 |
| Statistics, separate development book | 69 | 18,938 |

These are university survey texts. Only 22 training passages are explicitly structured worked examples. Statistics measures cross-subject transfer. It cannot substitute for new within-domain checks. Before an extended run, add independently reviewed proof and derivation collections, algorithms and programming explanations, advanced research and broader long-form prose. Reserve fresh works by domain before packing. Compare new shards against this one and the same evaluation exclusions. Profile one pass with the actual optimizer batch before choosing a session length.

**Provenance.** [Source revisions and attribution](docs/results/x64-stage5/books.json) · [exclusion inputs](docs/results/x64-stage5/inputs.json) · [checksums and rejection counts](docs/results/x64-stage5/manifest.json) · [review and quarantines](docs/results/x64-stage5/review.json). Use the license and metadata in the archived 2022 revisions. Only CC BY 4.0 collections with matching archive licenses were admitted. Exclude third-party media. The calculus archive has different terms and is excluded. Introductory statistics editions were kept out of training to protect the Statistics holdout.

**Checks.** The converter rejects unsupported structures, incomplete examples, ambiguous units, missing references, worksheet blanks and malformed text. It preserves adjacent explanatory paragraphs inside sections. Candidate passages are 128–1,023 tokens. Remove shared normalized 13-word sequences and passages with at least 30% of their unique five-word sequences in previously retained text. Protect the holdout first. Three candidate passages triggered the 13-token exclusion index. Both packed files passed the final scan, including across scan chunks. Exclusions include all nine public benchmark tasks, WikiText validation and test, the earlier academic sample, Step 4 windows and development prompts. This detects exact token overlap, not paraphrases. The school exam was never opened. Legacy X64 pretraining overlap remains unknown.

Reviewed 40 sampled excerpts per archive and spot-checked solutions. Examples include 12 V times 5,000 C and 60,000 C giving 60,000 J and 720,000 J, a biconcave lens radius of 22 cm, the approximate aluminum transition energy of 1,469 eV and the held-out fraction 3/40 = 0.075. A semiconductor passage reversed the majority carriers and some exponents changed the meaning of units. Quarantines and filters address the observed defects. Sampling cannot certify every statement.

**Local build.** Use the private out/step5/books-01 folder. Each little-endian uint16 stream includes one GPT-2 EOS (50256) per passage, for 544,260 training and 19,007 development IDs. JSONL records store original module pointers, text hashes, zero-based token offsets and lengths excluding EOS. Preserve boundaries when loading. Review files repeat selected passages and must never be added to the token stream. The build reproduced byte for byte. Only the manifest bound to the review is accepted by the verifier.

From the repo root with numpy, pyarrow, tiktoken and tokenizers installed, restore the private inputs in the exclusion lock and run the following. Choose an unused output folder. A new manifest requires its own review.

```sh
python -m tools.step5_fetch
python -m tools.step5_refs
python -m tools.step5_build books-rebuild
python -m tools.step5_verify out/step5/books-rebuild
```

## Step 5B · machine-checked mathematics · 13 December 2026

**Status.** Private CPU data build complete. No model loaded, GPU job submitted, publication or change to training state. The recommended first candidate is the proof-dense index, pending a later matched experiment. No measured gain in model ability yet.

[Examples and source links](docs/results/x64-stage5-math/examples.md) · [verification output](docs/results/x64-stage5-math/verification.txt) · [audit](docs/results/x64-stage5-math/audit.json) · [archive](docs/results/x64-stage5-math/archive.json) · [context set](docs/results/x64-stage5-math/context.json) · [priority index](docs/results/x64-stage5-math/priority.json)

| View | Training records | Content tokens | Development records | Development tokens |
|---|---:|---:|---:|---:|
| Full proofs | 23,893 | 39,832,185 | 1,375 | 2,662,848 |
| X64 context | 70,973 | 42,693,528 | 757 | 383,257 |
| Priority subset of X64 | 46,947 | 29,328,724 | Same X64 holdout | Same X64 holdout |

**Use one view only.** The archive preserves uninterrupted proofs. The X64 view repeats some assumptions to support short derivations. These counts overlap. Token counts above exclude EOS. The 1,024-ID limit includes EOS. All records use the GPT-2 vocabulary and little-endian uint16. The X64 view spans 23,885 parent proofs, with 15,705 whole proofs and 55,268 connected excerpts, totaling 474,550 training inferences. Of these, 215,432 have an equality symbol, including nested or conditional equalities.

### Source and checks

Use the [31 August 2022 set.mm revision](https://github.com/metamath/set.mm/tree/27abc3a4bf1fb61d403cba8203397d6b64a5801a) by Norman Megill and the Metamath contributors, [CC0](docs/results/x64-stage5-math/LICENSE). The build preserves the original formula tokens and adds structural labels. It excludes prose comments, unverified paraphrases, external model outputs, bare axioms as training targets, deprecated appendices and user mathboxes. Rules and definitions from the database remain available as dependencies. Subjects include algebra, analysis, topology, set theory, number theory, geometry and category theory.

1. The pinned Metamath 0.195 verifier accepted all 40,413 proofs. Independently decompressed and replayed 26,039 main-section proofs, checking types, substitutions, essential hypotheses, distinct variables, stack operations and conclusions. The exporter omits syntax construction steps. Preserve the original database to replay them.
2. Reserved the graph theory section for development. Suppressed 107 proofs with fewer than two inference steps, 496 normalized statement repeats, 59 repeated goal and rule outlines, 83 exclusion hits and 26 graph targets previously present as training formulas under variable renaming. Shared foundational lemmas and standard symbols are expected. Exact-token exclusion covers prior textbooks and the previous reference index. Formula equivalence beyond variable normalization was not exhaustively tested. The school exam remained closed.
3. Keep connected excerpts of long proofs, at most twelve per parent, without using the same source inference twice. Incoming edges become explicit given formulas. Preserve types and distinct-variable restrictions. Emit a local conclusion and locally renumber the references. Omit any excerpt exceeding the context budget. Suppress 1,161 duplicate statements and 22 additional exclusion hits. Only complete proofs are evaluated in the graph holdout.
4. An independent output reader compared all 25,268 archive records and all 71,730 X64 records to the pinned proof trace, including formulas, premises, step ordering, source coordinates, boundaries and the exclusion scan. Reviewed 40 training excerpts sampled with seed 5203. The checks establish derivability relative to the source axioms and stated assumptions. They do not establish consistency of the axioms, accuracy of an informal interpretation, or natural-language reasoning ability.
5. The priority index requires at least three inferences and at least half the text tokens in the proof body. Identical proof bodies are indexed only once. It contains 12,008 whole proofs and 34,939 excerpts, with 20,315,535 proof-body tokens. This threshold is a selection heuristic. Verify transfer and general-language retention before scale-up.

### Reading the private data

Use out/step5/math-priority/priority.jsonl to select ranges in out/step5/math-1024/train.bin. Each offset is in tokens. Read length content IDs and the following EOS. The absolute proof_start offset allows loss masking. Use the index order, respect document boundaries, and keep dev.bin separate. The archive in out/step5/math-01 is for reference. Its derivations.jsonl combines both splits for lookup and must never be used as a training stream.

### CPU reproduction

Requires the Step 5A reference index and books-01, Python with NumPy, PyArrow and tiktoken, and Linux amd64 with dpkg-deb. Run the integrity check on the existing build with the command below.

```sh
.venv/bin/python -m tools.step5_math_gate
```

For a clean rebuild use empty output paths. Fetch verifies the Ubuntu verifier package and pinned public archive hashes. The original worked examples and scripts are local. No Kaggle or Hugging Face credentials are required for the math source.

```sh
python -m tools.step5_math_fetch
python -m tools.step5_math out/step5/math-01
python -m tools.step5_context out/step5/math-01 out/step5/math-1024
python -m tools.step5_math_verify out/step5/math-01 out/step5/math-1024
python -m tools.step5_math_priority out/step5/math-1024 out/step5/math-priority
python -m tools.step5_math_gate
```

### Step 5B source review · OpenAI math · 13 December 2026

Historical decision before the 14 December clarification. Exclude [openai/math](https://github.com/openai/math) from pretraining, including Lean files and reasoning summaries. The repository identifies the material as model-generated. That conflicts with this project's training-data criteria even if an individual proof checks. The README reports 748 manuscripts in 379 families and approximately 42% formalization of top-line results. The [history](https://github.com/openai/math/blob/main/history.md) records withdrawals and revisions. The [Lean catalogue](https://github.com/openai/math/blob/main/lean/formalization.yaml) lists partial progress and an unchecked review status. The [Comparator setup](https://github.com/openai/math/blob/main/lean/ComparatorChallenges/README.md) is useful as a reference for separately checking that a Lean proof establishes its intended statement. This was a source review only. No Lean compilation, corpus changes or GPU use.

## Step 5C · Lean mathematics · 13 December 2026

**Hold version 4 after sample review.** Use [private Kaggle CPU](https://www.kaggle.com/code/subhajitlucky/kalia-lean-proof-cpu) for all further preparation, tests and verification. Leave the laptop out of computation. No GPU, TPU, model weights, exam items or training in this job. The private input dataset contains the pinned archives and earlier overlap checks. Keep the result separate from the training mix.

Use [Mathlib3 at a24b4965](https://github.com/leanprover-community/mathlib3/tree/a24b49651609f10c8f7da60bf328c540d85d9252) with Lean 3.33.0. Preserve Apache 2.0 attribution. The [five source spot checks](docs/results/x64-stage5-lean/spot-checks.json) cover only selected modules.

1. Verify the archive digests. Export the library and propagate excluded assumptions through expression dependencies, including types, proof terms and inductives. Only classical choice, propositional extensionality and quotient soundness are allowed as explicit axioms. The [export format](https://github.com/leanprover-community/lean/blob/v3.33.0/doc/export_format.md) also uses axiom entries for runtime constants. Exclude dependent declarations.
2. Check imports at Lean trust level zero. Match theorem names and source positions to the pinned original files. The kernel checks compiled declarations. Extracted snippets may depend on imports and section variables. They are not individually compiled standalone files.
3. Reserve simple graph modules for development and exclude their importers from training. Filter duplicates and prior token overlaps. Pack 90–1,023 GPT-2 content IDs plus EOS. Recheck source linkage, disjoint modules, hashes, offsets and decoding on Kaggle.
4. Review 40 training excerpts sampled with seed 5302 before admitting a shard. Require at least 36 substantive excerpts and investigate any broken proof boundary. No gain in model quality can be inferred from these data checks.

Run history through submission of version 4. The separate leanchecker process exited with signal 9 in version 1. Version 2 failed on the log path. Version 3 incorrectly applied an axiom restriction to the whole environment. Version 4 runs the export and Lean kernel serially, filters dependencies per declaration and passed all ten Kaggle unit tests. No standalone leanchecker replay is claimed.

Version 4 passed the export audit at 320 seconds. The export contained 166,570 definitions. Eight I/O constants were disallowed and 119 dependent definitions were excluded. Export SHA-256 was febc4675d1eacbabb84e05a5dd7e5855212b5b3f5097ff843d85ae97263d3937. The trust-zero import check started. These counts precede source selection and are not training record counts.

### Step 5C review · 14 December 2026

Version 4 completed the trust-zero import and packing checks. Its 14,219 training records contain 2,942,886 content tokens, with 30 development records separate. All 40 sampled excerpts recompiled in context on Kaggle CPU. Only 35 met the substantive reasoning criterion, below the 36 required. Keep this build out of training. See the [individual verdicts and replay evidence](docs/results/x64-stage5-lean/review.md). No GPU or training used.

### Step 5C strict subset · 14 December 2026

**Passed sample review, training paused.** The [Kaggle CPU build and individual review](docs/results/x64-stage5-lean/strict/review.md) retained 3,088 training records and 1,213,885 content tokens. Use this candidate in place of the original Lean shard. Keep the same 30 development records isolated. All 40 new samples recompiled in context. I rated 39 substantive against the 38 required. This meets the sample threshold only. No GPU, training, publication or model change.

### Step 5C selection · 14 December 2026

Use only the strict Lean subset for future mixture experiments. Exclude the original Lean shard to avoid duplicating these proofs. Keep the development split separate and X64 frozen.

## Step 5D · English worked mathematics · 14 December 2026

**Selected for a later pilot. Training remains paused.** The user permits high-quality independently checked synthetic data and rejects distillation. Origin alone no longer rules out a source. Keep teacher imitation, answer-trace copying and model-to-model weight transfer out. The 5B OpenAI math screening is historical. The repository has no automatic admission and was not used for this build.

[Review, sample and reproduction](docs/results/x64-stage5-english/review.md) · [Final manifest](docs/results/x64-stage5-english/exact.json) · [Private version 2](https://www.kaggle.com/code/subhajitlucky/kalia-exact-english-cpu/versions/2)

Kaggle CPU generated and rechecked 176,000 English problems with 821,614 numbered steps and 34,573,117 content tokens using exact arithmetic across 22 methods. Hold out least squares and residues (800 problems). Review covered 44 examples. Use the 2,816-record pilot index first to limit repeated phrasing. Do not concatenate the pilot with the full set or include the prior build. Keep the forum, ProofWiki, calculus and Metamath annotation experiments outside this selection. Preserve the strict Lean choice from Step 5C. No GPU, training, model changes or publication.

## Step 5E–5K · private CPU data preparation · 14 December 2026

[Build and review](docs/results/x64-stage5-mix/README.md) · [Kaggle source collection](https://www.kaggle.com/code/subhajitlucky/kalia-science-inputs-cpu/versions/1) · [Parallel workers and packing](https://www.kaggle.com/code/subhajitlucky/kalia-stage-five-cpu/versions/1)

5E, 5F, 5G and 5I produced 118,224 worked training examples with 27,802,492 content tokens across algorithms, robotics and control, advanced mathematics and ordering logic. Each source passed 40/40 in a method-balanced sample. Templates recur. Keep the full pool for controlled sampling. Step 5H scored 23/40 and remains excluded. Rebuild that technical reading source before considering it again. Continue using the earlier 5A textbooks.

5J screened for prior overlap and duplicates and isolated development material. The broad research sample scored 37/40. The narrower robotics, math and physics sample scored 38/40. Only 35 individually reviewed abstracts were selected after three extra editorial exclusions. Treat these as technical reading. They are not full papers or independently checked proofs. Keep the first mixed index and version 1 of the combined pilot out of training.

5K data preparation completed. Use [private pilot version 2](https://www.kaggle.com/code/subhajitlucky/kalia-stage-five-pilot/versions/2) and its [final manifest](docs/results/x64-stage5-mix/pilot-summary.json). All 6,203 records and 1,642,565 content tokens were checked against the parent files. The training experiment is pending. Original X64 remains frozen. No model access, GPU use, distillation or publication occurred in this phase.

Next, when training is authorized, check baseline retention, then compare a short continuation against the unchanged X64 under matched evaluation. Start from the Step 4 candidate rate of 1e-5, verify exact checkpoint recovery including optimizer, schedule, RNG and data cursor, and measure held-out transfer before extending. Do not repeat the small pilot to fill the GPU budget.

## Phase 1 · 3,000-item baseline · 14 December 2026

**Completed on private Kaggle CPU.** [Protocol, run history and domain results](docs/results/x64-phase1/README.md) · [Scores](docs/results/x64-phase1/phase1.json) · [Independent score audit](docs/results/x64-phase1/audit.json). Original X64, no loop, training or weight edits. Keep the sealed exam untouched. Attach phase1-refs.bin to future data builds as a separate exclusion index.

X64 ranked 636/2,500 keys first (25.44%, group interval 24.64–26.24%) and started with the right integer 11 times. A simple proximity rule scored 698. English baseline is 4.50713 nats/token on 500 passages. Do not infer reasoning improvement from format or training loss alone.

**Next decision.** Run a matched format diagnostic before the training pilot, including short answer cues and examples from independent problems. Keep original scores frozen. When training is authorized, run a short plain-X64 continuation with pilot V2, validate checkpoint recovery, compare to baseline, and stop extension if English loss increases by more than 0.03. Then decide on architecture before bulk pretraining. Compare one reversible change against a matched single-pass control at equal compute, with original X64 as a reference. Repeat the gated loop only if there is a new reason to expect gains. Step 4 found no reliable advantage over the 512-parameter scale control. Keep the failed memory design off. Require paired gains on confirmation data and retention before promotion.

## Phase 1B · prompt and arithmetic diagnosis · 14 December 2026

[Protocol, comparisons and three private jobs](docs/results/x64-phase1b/README.md). Frozen X64 completed 4,824 observations and 1,800 follow-up controls on Kaggle CPU. No model edits, training or accelerator use. The scoring audit replayed all 4,824 main observations. Same-method examples yielded 254 numeric starts and 10 correct starts on 256 prompts. Equation-only gave 237 and 4. Rotating the choices changed the preferred answer 364/400 times. No prompt cleared both decision gates. The best in-range copy format reached 77/100. Addition and multiplication peaked at 12/100 and 19/100 under the follow-up scoring rule.

Next when authorized, run the plain pilot first. Compare to an equal-token early arithmetic curriculum from the same starting weights before spending on an architecture retrofit. Keep the original baseline and the 0.03 English loss guard. Reserve fresh confirmation prompts and exclude the diagnostic examples from training. This finding supports a controlled experiment. It does not establish a training-data or architecture cause.

## Phase 1C · elementary and reasoning curriculum · 16 December 2026

**Curriculum built, reviewed and audited on private Kaggle CPU; training paused.** [Build manifest](docs/results/x64-phase1c/curriculum.json). Eight procedural streams: A number representation, B numerical reasoning, C whole-number arithmetic, D decimals/fractions/percentages, E algebra, F word problems into equations, G deduction, and H robotics and mechanics. The build replayed every packed record and checked hashes, boundaries, labels and exact token counts.

| Stream | Train records | Train tokens | Dev records | Dev tokens |
|---|---:|---:|---:|---:|
| A · number representation | 100,000 | 2,474,389 | 500 | 12,317 |
| B · numerical reasoning | 100,000 | 8,790,913 | 500 | 44,074 |
| C · whole-number arithmetic | 500,000 | 46,333,930 | 500 | 43,969 |
| D · decimals, fractions, percentages | 200,000 | 17,972,801 | 500 | 44,931 |
| E · algebra | 200,000 | 19,257,962 | 500 | 47,775 |
| F · word problems into equations | 200,000 | 27,755,568 | 500 | 69,947 |
| G · deduction | 200,000 | 31,430,741 | 500 | 78,786 |
| H · robotics and mechanics | 100,000 | 11,983,166 | 500 | 59,606 |
| **Total** | **1,600,000** | **165,999,470** | **4,000** | **401,405** |

This records the latest Kaggle CPU build (version 3); the earlier version 2 snapshot remains in [version2.json](docs/results/x64-phase1c/version2.json) and is superseded. The version 3 build ran in 309.43 s and recorded 5,441,522 training steps. It excluded 2,865 input tuples and 51,377,691 prior overlap windows, with 262,874 candidate rejections dominated by duplicate and evaluation-tuple filters. Sample reviews passed 40/40 for all eight streams: A and C ([review](docs/results/x64-phase1c/review-AC.md)), B and H ([review](docs/results/x64-phase1c/review-BH.md)), D and E ([review](docs/results/x64-phase1c/review-DE.md)), and F and G ([review](docs/results/x64-phase1c/review-FG.md)). Minor variety issues remain: B has no rounding ties and its rank examples always contain four negatives and three positives; G room targets are no longer always singleton rooms, but templates still repeat. No wrong answer was found in the reviewed samples.

**Independent audit passed.** [Audit script](tools/phase1c_audit.py) · [Audit result](docs/results/x64-phase1c/audit.json) · private Kaggle CPU kernel `subhajitlucky/kalia-foundations-audit` version 1 completed on 17 December in 153.03 s. It checked all 40 file hashes, replayed all 1,604,000 records, validated answers with independent arithmetic rules, checked token round-trips, counts and styles, and confirmed 1,604,000 unique question hashes. Matches the version 3 manifest totals exactly. Phase 2 blockers cleared and the pilot ran below.

## Phase 2 · controlled GPU continuation · 16–17 December 2026

**Protocol frozen 17 December 2026 before launch. Completed on private Kaggle T4, kernel version 2, 1,470.15 script seconds.** [Results and limitations](docs/results/x64-phase2/README.md) · [Training manifest](docs/results/x64-phase2/training.json) · [Probe arrays](docs/results/x64-phase2/) · [Kernel metadata](docs/results/x64-phase2/kernel.json) · [GPU script](tools/phase2_gpu.py) · [Packaging script](tools/package_phase2.sh). Version 1 failed after rollback in the checkpoint verifier; its partial result is preserved as [v1-failure.json](docs/results/x64-phase2/v1-failure.json), the verifier was fixed, and version 2 reproduced the same first-arm numbers. The job compared plain pilot V2 against an equal-token mixture that replaces 412,377 tokens of repeated procedural content with Phase 1C streams A–H (weights 12/10/32/10/10/10/8/8), starting from original X64. The stream has 1,648,768 tokens (6,203 EOS boundaries); each arm trained **201 steps** of 8,192 tokens (1,646,592 tokens) with checks at steps 16, 64, 128 and 201. English-loss increase above 0.03 or worsened held-out foundation loss triggered rollback; checkpoint save and reload were verified. Plain and curriculum arms first ran at 1e-5; the 5e-6 pair ran as a retention fallback because the 1e-5 pair did not both complete.

**Decision rule.** Primary comparison is curriculum minus plain at 1e-5. Both final arms must satisfy the English guard (increase ≤0.03 nats/token vs original X64) and not worsen the mean eight-stream development loss vs original X64. Promote the curriculum mixture to a later confirmation only if its final mean development loss is at least 0.01 nats/token below plain, it is lower on at least 6 of 8 streams, and no stream is worse than plain by more than 0.03. The 5e-6 pair is a retention fallback and must meet the same comparison rule to replace it. Report all arms, rollbacks and probe rankings; probes and losses are development diagnostics only, not evidence of reasoning gains. If no pair qualifies, retain original X64 and do not extend.

### Phase 2 result · 17 December 2026

| Arm | LR | Status | Last check | Saved step | English Δ vs X64 | Dev loss | Probe rank / top-1 |
|---|---:|---|---:|---:|---:|---:|---:|
| Original X64 | — | baseline | — | — | 4.50715 | 3.29233 | 636 / 11 |
| Plain | 1e-5 | Rollback step 201 | 201 (saved 128) | 128 | +0.04295 | 2.97538 | 646 / 24 |
| Curriculum | 1e-5 | Rollback step 128 | 128 (saved 64) | 64 | +0.03864 | 2.48408 | 644 / 36 |
| Plain | 5e-6 | Completed | 201 | 201 | +0.01340 | 2.96805 | 645 / 24 |
| **Curriculum** | **5e-6** | **Completed** | **201** | **201** | **+0.02483** | **2.54422** | **631 / 49** |

Both 1e-5 arms crossed the 0.03 English-loss guard. The 5e-6 fallback pair completed within the guard and met the frozen comparison rule: curriculum dev loss was **0.42383 nats/token below plain** (2.54422 vs 2.96805), better on **8/8 streams** (improvements 0.2732–0.7359; none worse), and both final losses beat original X64. **Decision: promote the curriculum mixture at 5e-6 to a later fresh-confirmation comparison; no 1e-5 candidate qualifies.** Probe gains are descriptive only. This was one construction seed, one run per arm and 1.65M tokens, evaluated on already-used development streams and probes. Keep original X64 frozen and the release baseline unchanged. Do not extend to a long run or bulk pretraining yet; reserve fresh prompts, seeds and an independent confirmation split first, and decide architecture before scale-up. Training remains paused.

## Phase 3 · fresh confirmation set · 17 December 2026

**Protocol frozen; fresh set built, audited and independently verified on private Kaggle CPU; bounded GPU confirmation run completed and failed the frozen rule (result below).** [Frozen protocol](docs/preregistrations/2026-12-17-x64-phase3-confirmation.md) · [Set manifest and results](docs/results/x64-phase3/README.md) · [Manifest](docs/results/x64-phase3/manifest.json) · [Audit](docs/results/x64-phase3/audit.json) · [Build script](tools/phase3_build.py) · [Audit script](tools/phase3_audit.py)

Private build kernel `subhajitlucky/kalia-x64-confirmation-data` version 4 completed in 59.4 s; independent audit kernel `subhajitlucky/kalia-x64-confirmation-audit` version 3 passed in 14.56 s. The private output holds **384 prompts / 192 pairs** (two new draws, 48 prompts / 24 pairs per stream A–H, all 46 methods), **500 fresh 96-token WikiText-103 test passages** (48,000 targets), 40 review samples per stream and a **50,396-window new exclusion index**. Every prompt uses `Question: {question}\nAnswer:`, has exact normalized-question hash disjoint from all 1,604,000 Phase 1C train/dev records, and has token windows disjoint from 43,245,110 prior training/evaluation reference windows. English passages are disjoint from prior references and foundation training windows. Frozen baselines: copy-first integer 14/384, copy-last 12/384, global majority 4/384; copy-last pair flip 172/192 and both-correct 4/192. Review/audit confirmed 192 pair constraints, all answer rules, counts, English windows, reference index, baselines and review files.

**Known limitation.** Records are fresh seeds, operands, combinations and layouts from the same eight procedural template families as Phase 1C training; this is not an out-of-template transfer test.

### Phase 3 confirmation result · 17 December 2026

**Bounded GPU confirmation completed; frozen rule failed. Retain original X64 and stop; no longer-continuation preparation, architecture change, bulk training or release.** [GPU report](docs/results/x64-phase3/report.json) · [Full results and limitations](docs/results/x64-phase3/README.md) · [Frozen protocol](docs/preregistrations/2026-12-17-x64-phase3-confirmation.md) · [GPU script](tools/phase3_gpu.py). Private Kaggle Tesla T4 kernel `subhajitlucky/kalia-x64-confirmation-gpu` version 1 completed in 1,045.99 script seconds. Original X64 remained frozen. Both arms completed 201 steps at 5e-6 and reloaded their checkpoints: plain English +0.01346, mixed dev 2.96806; curriculum English +0.02395, mixed dev 2.54423. On the fresh 384-prompt suite exact generated answers were X64 1/384, plain 0/384, curriculum 17/384 (4.43%); answer NLL was 6.7121, 6.4558 and 5.4901. Curriculum improved NLL over plain by 0.9657 nats/token (95% paired interval 0.8917–1.0415; better on 8/8 streams) and beat the 15/384 best shortcut (3.91%).

Frozen-rule decision: **promote = false**. The accuracy route failed (+4.43 points is below the 5-point bar and only 4/8 streams were strictly better). The likelihood route failed the sensitivity guard: curriculum pair-flip rate fell to 78.1% from plain 93.8% (15.6-point drop; 5 points allowed), with 88 empty responses and 42 identical-output pairs versus 0 empty and 12 identical for plain. The lower NLL therefore partly reflects collapse onto repeated or empty responses. Retention, NLL per-stream and shortcut guards passed, but both promotion routes failed. Retain original X64 as the frozen baseline and stop; training remains paused.

## Kalia-Advanced-v1 · new authorized 150M continuation · 17 December 2026

**User authorization supersedes the Phase 3/4 stop for a new bounded, audited continuation.** [Plan](docs/plans/2026-12-17-kalia-advanced-v1.md) · [Dataset manifest](docs/results/kalia-advanced-v1/manifest.json) · [Data kernel metadata](docs/results/kalia-advanced-v1/data-kernel.json) · [Training kernel metadata](docs/results/kalia-advanced-v1/gpu-kernel.json) · [Training config](configs/kalia-v150-advanced.yaml)

**Architecture decision.** Continue the proven X64 147,803,904-parameter model (38 × 512, GPT-2 BPE, RoPE, RMSNorm, SwiGLU, QK-Norm, soft-cap 30, tied embeddings, Muon + AdamW). A random-init 149M 34 × 576 GQA model from `docs/architecture/kalia-v150.md` cannot be trained to parity with available quota; do not waste budget on speculation.

**New dataset Kalia-Advanced-v1, 500,000,483 GPT-2 tokens.** Private Kaggle CPU build `subhajitlucky/kalia-advanced-v1-data` version 5 completed in 842 s: **420,000,788 FineWeb-Edu** tokens (5 shards, int_score ≥4, ODC-By) + **79,999,695 verified math/STEM/proofs/textbook** tokens from already audited stage-five/Phase 1C training shards (OpenStax, Metamath, strict Lean, exact English worked math, algorithms/robotics/math/logic). **1,790,718 held-out validation tokens** (FineWeb-Edu hash holdout + existing dev slices). Eval exclusion index 1,324,705 windows (Phase 1/3/4 references, all existing dev shards, full WikiText-103 validation/test); 138 FineWeb documents rejected for overlap. Python-Edu was rejected because its public parquet lacks file contents. Files: `train.bin` SHA `ad4b4588…`, `val.bin` SHA `33f7b6a1…`, 40 review excerpts each for FineWeb-Edu and verified sources.

**Training run.** Private dual-T4 kernel `subhajitlucky/kalia-advanced-v1-train` version 2 is running in bounded 5-hour sessions from frozen X64 checkpoint hash `29f67da8…`: continued cosine from absolute step 4,801 to 5,800 (muon 0.01, AdamW 3e-4, floor 0.1, batch 524,288 tokens/step), 999 steps = 523,763,712 tokens (~1.05 epochs), checkpoints every 20 min, held-out validation every 250 steps, resumable from saved checkpoint. Previous sessions must not be promoted; keep X64 unless held-out loss and later retention/fresh generated-answer gates improve.

## Phase 4 · diagnostic and direct-answer / answer-masked fix · 17 December 2026

**Zero-GPU diagnostic and bounded CPU/GPU confirmation completed; frozen rule failed again. Retain original X64 and stop.** [Frozen protocol](docs/preregistrations/2026-12-17-x64-phase4-direct-answer.md) · [Full results and limitations](docs/results/x64-phase4/README.md) · [Manifest](docs/results/x64-phase4/manifest.json) · [Audit](docs/results/x64-phase4/audit.json) · [GPU report](docs/results/x64-phase4/report.json) · [Diagnostic](docs/results/x64-phase3/diag.json)

Private Kaggle CPU diagnostic `subhajitlucky/kalia-x64-phase3-diagnostic` version 1 loaded the saved Phase 3 checkpoints and found **all 88/384 empty curriculum outputs stopped immediately on the newline token** (0 EOS; plain had none). The targeted fix rendered 16,040 existing Phase 1C training records as direct-answer `Question: q\nAnswer: y` + EOS with loss masked to answer/EOS tokens (same 412,377-token pilot replacement quota and A–H weights), tested from frozen X64 at 5e-6 for 201 steps against unchanged pilot plain on a new Phase 4 fresh split (384 prompts / 192 pairs, 500 fresh English passages, 450 source lines with later prefixes, new exclusion index; independent CPU audit passed).

Private Kaggle T4 run `subhajitlucky/kalia-x64-phase4-gpu` version 1 completed in **1,022.36 script seconds**. Both arms completed and reloaded: plain English +0.01909, mixed dev 2.96805; fixed English +0.00498, mixed dev 2.93802. Fresh exact answers: X64 1/384, plain 0/384, fixed **16/384 (4.17%)**; answer NLL 6.6705, 6.4385, **5.2149**; empty outputs fixed **1/384** (vs plain 0, Phase 3 curriculum 88); pair flip 170/192 (88.5%) vs plain 181/192 (94.3%); identical pairs 22 (21 nonempty) vs plain 11; both-correct pairs 4.

Paired bootstrap (seed 6302): accuracy difference **+4.17 points** (95% interval +2.08 to +6.51), only **3/8 streams** strictly better; NLL improvement **+1.2236 nats/token** (95% interval +1.1289 to +1.3201), better on 8/8 streams. **Decision: promote = false.** Retention and anti-collapse (≤5% empty) passed, but the accuracy route missed the 5-point and 6/8-stream bars; the likelihood route failed both sensitivity (pair-flip drop 5.7 points >5 allowed) and shortcut guards (16/384 below best baseline 19/384 = 4.95%). The fix removed newline-empty collapse but produced a repeated-answer mode (e.g. `4` on 24 prompts) and did not clear the predeclared gates. Retain original X64 as frozen baseline and stop; no longer confirmation, architecture change, instruction tuning, bulk training or release.


## Corrected nine-task benchmark · 18 December 2026

**Completed; closes the 150M free-tier training line.** [Full report](docs/results/corrected-9task/README.md) · [Raw results](docs/results/corrected-9task/report.json). Private GPU kernel `subhajitlucky/kalia-corrected-9task-eval` v1 ran all three checkpoints in one session with corrected `joint-context-continuation-v2` tokenization, `lm-eval 0.4.9`, limit 2,000/task, 0-shot. Results resolve the D125 provisional comparison for these checkpoints: **v0.3.1 0.4258, X64 0.4435, Advanced-v1 0.4310** mean accuracy. X64 remains +1.77 pp above v0.3.1 but below the 46.8% release threshold; Advanced-v1 is −1.25 pp below X64 (BoolQ −11.05 pp, LAMBADA −4.15 pp, partially offset by ARC-Easy +2.95 pp, SciQ +1.30 pp, WinoGrande +1.10 pp). **Decision: do not promote Advanced-v1; keep v0.3.1 as public base and X64 as best private research checkpoint; stop free-tier 150M pretraining. Any future attempt requires a new externally resourced/data hypothesis.**
