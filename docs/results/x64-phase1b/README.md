# Phase 1B · prompt sensitivity on frozen X64

Protocol set before scoring on 14 December 2026. One private Kaggle CPU job at a time, four FP32 threads, 90 minute limit, no training or accelerators. No school exam. Source package assembled with bash tools/package_phase1b.sh /tmp/kalia-phase1b. Frozen Phase 1 source hashes and original checkpoint are required. Stop on hash, label, replay or finite-logit failure.

Select four complete groups from each of 25 Phase 1 methods using seed 61404. Test the same 400 items under raw completion, Q and Answer formatting, explicit integer instructions, two unrelated examples with and without work, visible choices in two orders and 32 greedy scratch tokens followed by a forced Answer cue. Scratch uses a fixed budget including any EOS. It tests the utility of short generated context. A subset of 256 questions supports mechanically checked arithmetic expressions, with and without original prose, plus two new same-method examples with and without work. The supplied expression removes the setup task. Compare raw and demonstrated copying, addition and multiplication separately on 100 inputs per operation. These controls cannot establish broad mathematical skill.

Primary comparison is Answer cue minus original on valid numeric starts and correct integer starts. Report descriptive paired normal 95% intervals by four-question group. With 100 groups and SD 0.25, about 7 percentage points are detectable at 80% power. Other contrasts are exploratory. Apply the Phase 1 leading-space single-token integer rule, with any immediately following digit disallowed. Count the four-candidate rank separately. A format improvement alone is insufficient. Require positive paired gains in correct starts and ranking above the proximity shortcut before recommending a prompt for reasoning. Recheck apparent gains on fresh data. Compare exact frozen baseline decisions before using the results. No tuning or architecture changes.

## Phase 1B results

[Private study v1](https://www.kaggle.com/code/subhajitlucky/kalia-x64-prompt-study/versions/1) · [Private scoring audit v1](https://www.kaggle.com/code/subhajitlucky/kalia-x64-prompt-audit/versions/1) · [Full metrics](diagnosis.json) · [Audit results](audit-b.json)

X64 ran on Kaggle CPU for 530 seconds inside the main script. The cache and last-position projection agreed with the ordinary model on the numerical check. All 400 original numeric flags, answer-prefix decisions and ranked choices matched Phase 1. The audit replayed the saved first two tokens and candidate scores for all 4,824 observations, including 600 controls. No weights changed.

| Format | Questions | Numeric starts | Correct starts | Top of four |
|---|---:|---:|---:|---:|
| Original | 400 | 66 | 2 | 100 |
| Answer cue | 400 | 49 | 2 | 102 |
| Integer instruction | 400 | 27 | 2 | 108 |
| Two unrelated examples | 400 | 216 | 5 | 99 |
| Same two with calculations | 400 | 200 | 4 | 95 |
| Visible choices | 400 | 171 | 34 | 105 |
| Same choices rotated | 400 | 181 | 35 | 99 |
| 32 generated tokens and answer cue | 400 | 3 | 0 | 95 |
| Original on expression subset | 256 | 65 | 2 | 65 |
| Expression only | 256 | 237 | 4 | 74 |
| Problem and supplied expression | 256 | 220 | 5 | 64 |
| Two same-method examples | 256 | 254 | 10 | 67 |
| Same two with calculations | 256 | 206 | 5 | 69 |

The primary answer cue changed correctness by 0 percentage points (paired descriptive 95% interval −0.98 to +0.98) and numeric starts by −4.25 points (−13.33 to +4.83). The shortcut scores 112/400 or 68/256 on the corresponding rows. Expression-only ranking beat it by 2.34 points with interval −0.69 to +5.38. The same-method examples improved correct starts by 3.13 points (+0.57 to +5.68) while ranking stayed below the shortcut. No method cleared both gates. Secondary comparisons are exploratory and unadjusted for multiplicity.

- In 192/400 baseline cases X64 started with a newline. Under the same-method examples the first token was almost always numeric. Even loose two-token matching gave only 10 correct there.
- On raw equations the most common starts were 0 and 1, together 182/256. A post-hoc check subtracting each candidate's average log score within a related quartet raised ranking to 37.89%. This relies on access to related prompts and a balanced set. It indicates some input sensitivity but cannot establish calculation or stand-alone performance.
- The first option ranked highest 347 and 350 times across the two orders. Rotation changed the winner on 364 items. Just 10 had a correct winner both times.
- Of 400 short generated work segments, 371 contained a repeated four-word sequence, 80 had a digit and none included an equals sign. This result is specific to 32 greedy tokens followed by a forced answer cue. A longer or differently decoded solution was not tested.
- Bare digit addition scored 1/100. Bare multiplication scored 17/100, including 16 products equal to zero. Predicting zero every time would get 19. The first controls used multi-digit demonstration operands, motivating a separate exploratory check.

The audit uses tools/phase1b_audit.py as audit.py and audit-kernel.json. The follow-up uses bash tools/package_phase1b.sh /tmp/kalia-1b-ctrl controls-kernel. Compare 100 inputs per operation across spaced, compact and verbal formats, with and without two small in-range demonstrations. Use five generated tokens and a leading integer parser that allows whitespace and rejects immediate decimal or fraction continuations. Do not pool these with the stricter primary scores.

## Follow-up controls and decision

[Private controls v1](https://www.kaggle.com/code/subhajitlucky/kalia-x64-format-controls/versions/1) · [Results](controls.json)

Each cell is correct out of 100, with no examples → two small demonstrations. Inputs cover all ordered digit pairs, with the copy task using their two-digit value from 0 through 99. Demonstrations avoid the query and its reversed pair. The score reads an integer prefix over five generated tokens, so disallowed decimals can lower counts compared with the main study.

| Format | Copy | Addition | Multiplication |
|---|---:|---:|---:|
| Spaced symbolic | 0 → 30 | 1 → 12 | 0 → 2 |
| Compact symbolic | 2 → 26 | 3 → 10 | 6 → 4 |
| Verbal | 23 → 77 | 10 → 10 | 19 → 5 |

The best copy result shows some capacity to reproduce a requested value. The best addition format produced 7 in 68 cases. Always answering 9 would get 10 sums correct. The best multiplication format ties the constant-zero baseline, though 9 correct products were nonzero. Results depend strongly on wording and demonstrations. Longer response quality, training-data composition, capacity and architecture as root causes remain untested.

**Decision.** Keep the original baseline. Use matched examples for format diagnosis only. A proposed next experiment compares plain pilot V2 against an equal-token mixture replacing part of the repeated content with checked number handling, arithmetic and word-to-equation examples. Use the same X64 start, schedule, token budget and checkpoints. Keep evaluation templates, demonstrations and input tuples out of the training generator. Reserve new operands, phrasings and combinations for confirmation. Check exact integer accuracy, input sensitivity, shortcut baselines and the English retention guard before scaling. No authorization to start training is implied.
