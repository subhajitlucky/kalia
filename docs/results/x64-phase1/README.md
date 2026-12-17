# Phase 1 · X64 development baseline · 14 December 2026

Frozen before inference. Private Kaggle CPU, four threads, FP32, 90-minute maximum, zero accelerator hours. Original X64 only. No training, no school exam, no deployment. Goal is to determine whether answer ranking and free numeric starts are usable diagnostics for a later matched pilot. This is a constructed development suite and reuses WikiText test material. It cannot establish public benchmark readiness.

- 625 groups each contain four distinct prompts with one varying input and four different integer keys. Each key is correct once. The model sees only the prompt. Rank the four possible leading-space GPT-2 tokens by log probability. A fixed preference scores exactly 25%. Also record unconditional greedy first-token hits and whether the next token starts with another digit. Greedy here is an integer-prefix check, not full-solution grading. Report numeric-format coverage, all groups with a constant choice, and exact four-of-four groups.
- The 25 methods have 25 groups each. Primary measure is pooled four-way ranking. Use a descriptive normal 95% interval over group means. Call above-baseline evidence only if its lower bound exceeds 25%. With independent groups and worst-case group SD 0.5 the 80% power scale is about 5.6 percentage points. Template repetition limits inference. Compare future runs on identical rows using paired group differences. Secondary measures include gold-token loss and greedy accuracy. If greedy accuracy is below 5%, do not rely on it alone to select a checkpoint.
- English uses 500 distinct 96-token WikiText-103 test prefixes after EOS. Score all 48,000 text targets. Record mean natural-log loss and perplexity separately. Retain the 0.03 nats/token regression limit for future paired comparisons. No combined accuracy across unlike tasks.
- Validate checkpoint and input hashes, answer consistency, counts, tokenization, cache agreement, finite outputs and absence of 13-token training matches against Step 5A, 5B context, strict Lean, 5D, E–I, research and pilot V2. Abort on failure. Legacy X64 data overlap is unknown. Reserve phase1-refs.bin before new data preparation. Store prompts, keys and per-item predictions only in private Kaggle output. Treat question generation and scoring as separate stages. No keys or alternatives in the prompt.
- Package using bash tools/package_phase1.sh /tmp/kalia-phase1 from the repository. Source assembly only on the laptop. Use kernel.json with the bundled script. Future comparisons must match question and English digests before drawing conclusions.

## Scope and run history

The corpus is an internal diagnostic. Arithmetic uses quantities, inverse operations, perimeter, division and means. Advanced math samples small determinants, modular inverses and polynomial integration. Robotics covers torque, acceleration and gears. Algorithms use sorted search, shortest paths and stacks. Logic uses order, sets and parity. Science covers waves, circuits and energy. Transfer combines paths, clocks, batching, bits and paired residues. The transfer label identifies alternate constructions, with no proof of unseen concepts in historic pretraining. These questions do not measure long derivations, broad conceptual science or realistic robotics performance.

The packaging script embeds source and manifests. The original question text and scores stay in the private output, with deterministic generators in this repository. Keep the generator out of pretraining. Use the frozen question and English files when testing a different model. The baseline script deliberately pins original X64. An experimental loader must explicitly pin the new checkpoint and preserve both evaluation digests.

Version 1 failed before scoring because NumPy was imported after the hash constants. Version 2 found no eligible shortest-path groups under the overlap screen. Version 3 changed the shortest-path representation and the direction of the intermediate arc, kept the exclusion rule and passed generation. The guard checked 42,779,591 distinct token-window hashes. Some prompts can be shorter than 13 tokens. Token matching does not detect paraphrases or shared solution methods.

The separate post-hoc audit uses tools/phase1_audit.py as audit.py with audit-kernel.json. It checks source digests, recomputes labels from the rendered numbers, checks per-item rankings and batch counts, and re-aggregates English loss. Numeric misses that match a number in the prompt are observable coincidences, not proof of copying. Nearest-to-last chooses the first tied option in the seeded order. These diagnostics were added after submission and before the scores were read.

## Completed baseline

[Private Kaggle evaluation v3](https://www.kaggle.com/code/subhajitlucky/kalia-x64-phase-one/versions/3) · [CPU audit v1](https://www.kaggle.com/code/subhajitlucky/kalia-phase-one-audit/versions/1) · [Full results](phase1.json) · [Audit](audit.json)

The original checkpoint ran in 399.5 seconds inside the evaluation script. The second job verified 2,500 keys by parsing the rendered inputs, replayed ranking from saved scores, and checked alignment and mean loss over 500 passages. This checks the scorer independently of the generator. The model was evaluated once.

| Domain | Four-way top rank | Correct integer start | Numeric starts |
|---|---:|---:|---:|
| Math | 126/500 | 6 | 227 |
| Advanced math | 77/300 | 0 | 70 |
| Robotics and mechanics | 74/300 | 5 | 100 |
| Algorithms | 73/300 | 0 | 0 |
| Logic | 72/300 | 0 | 0 |
| Science | 78/300 | 0 | 0 |
| Transfer | 136/500 | 0 | 7 |
| Total | 636/2,500 | 11 | 404 |

The pooled 25.44% interval of 24.64–26.24% includes 25%. No above-chance conclusion. X64 chose a constant answer in 470/625 groups, with no group fully correct. The greedy integer prefix was correct on 0.44%. In 2,096 cases the model failed the numeric-start rule. Of 393 wrong numeric starts, 99 matched a value in the prompt and 294 did not. This cannot diagnose what a longer response would have said. Gold first-token loss was 6.19886 nats. English loss was 4.50713 nats/token (passage SE 0.02632), perplexity 90.66.

The exploratory nearest-to-last-number heuristic scored 698/2,500 overall and 166/500 on transfer. Its access to the four candidates matches the ranking diagnostic only. Transfer's 136/500 is insufficient evidence for generalization. Future gains should beat the shortcut and the original checkpoint with paired uncertainty, reduce constant responses, and survive alternate wording and free generation. Generate a separately reserved confirmation sample before claiming a breakthrough. Do not tune on private prompts, keys, or model predictions.
