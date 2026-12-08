# N4, X65 and weight-edit evaluations, 2026-12-07

The JSON files are unmodified Kaggle output, preserved here with the evaluation
scripts used. The N4 manifest pins both checkpoints and input sets. The X65
report records checkpoint hashes and the prompts and outputs. Kaggle runs:
`subhajitlucky/kalia-n4-eval`, `kalia-chat-eval`,
`kalia-kv-exact-checkpoint-check`, `kalia-direct-weight-edit`, and
`kalia-parameter-audit`.

## N4 direct evaluation

The pinned N4 checkpoint scored 597/600 basic, 8/400 hard, and 600/600 and
400/400 format checks. The pinned X64 base scored 0/600 and 0/400. Pairing by
question, gold, and set was verified on all 1,000 records. The numerics probe
passed 25/25. The run used Tesla T4 FP32, while the frozen amendment specifies
FP32 weights with BF16 autocast. These are diagnostic results, not a registered
BF16 gate verdict. The hard set is exploratory and 18 gold solutions exceed
the 96-token generation limit. The nine-task N4 regression is pending.

## X65 chat

The chat arm scored C-1 1.00, C-2 0.30, C-3 0.40, C-4 7/29, C-5 0.05,
C-6 1.00, C-7 0.90. C-2, C-4 and C-5 miss their frozen bars. Base and chat
were evaluated with FP32 T4 rather than registered BF16. Context rows use
validation `assistant` as the reference and `key[:16]` as id; 29 eligible
rows were available. C-4 paired delta 0.1034 has bootstrap interval
[-0.0690, 0.2759]. These are small, partly heuristic screens; the general
regression and human review remain pending.

## Cache and direct edit

Across base, N4, and chat, three prompts per checkpoint and 32 teacher-forced
greedy-prefix steps per prompt gave 288/288 next-token matches on T4 FP32.
The maximum observed logit difference was 0.0000353. This does not establish
agreement for all evaluation prompts, contexts, stop rules or BF16.

The CPU FP32 direct-edit screen tested 20 basic, 20 hard and 20 instruction
questions per arm. The unedited chat arm scored 0/20, 0/20, 6/20; the N4 arm
20/20, 0/20, 1/20; the audit-guided attention edit 0/20, 0/20, 6/20; and the
late-layer control 0/20, 0/20, 7/20. The small screen did not establish a
transfer of math ability or a general improvement. These questions were already
used in previous evaluations and are unsuitable as fresh confirmation data.

The parameter scan counted 147,803,904 unique parameters and found zero
nonfinite values across each of the three checkpoints. Statistics by tensor
are in `parameter_audit.json`. Magnitude changes do not establish causality.

## Hard-problem qualitative inspection

Manual inspection of the first six hard failures found a skipped subtraction,
addition used for rectangle area, an invented repeated-number calculation for
an average, incorrect ratio division, a hallucinated speed for a time
conversion, and a fabricated function behavior for a code problem. These are
examples, not population-level estimates. Many outputs continue into new
questions after the first answer; the recorded parser scores the first answer.

## Follow-up development screen

`fresh_math_screen.json` contains 60 development and 40 confirmation questions
across four problem families. It has no exact match against the earlier 1,000
direct-eval questions; overlap with the training corpus has not been checked.
The confirmation split uses separately worded templates in the same four
families. It measures limited wording transfer, not unseen-family generalization.

`n4_edit_dev_kernel.py` evaluates development questions only on unedited N4,
an edit that adds half of the N4-minus-base attention output weight change in
layers 1–3, and a layers 35–37 control. Before running, the screening rule was
at least 6 more correct of 60 than N4, no family losing more than 2/15, and no
more than 2/20 loss on instruction checks. A passing edit remains a candidate
requiring separate confirmation and general-capability regression. These small
thresholds are exploratory and cannot establish statistical reliability.

Result: the development screen completed on Kaggle CPU FP32. Unedited N4,
the early-layer edit and late-layer control each scored 0/60 on the development
math examples and 1/20 on instruction checks. The edit missed the pre-set
+6/60 screening bar. No confirmation run or promotion follows. The raw
predictions are preserved in `n4_edit_development.json`.

## N4 nine-task regression, completed 2026-12-08

The T4 FP32 run pinned the N4 checkpoint and code and completed all nine tasks
using lm-eval 0.4.9, limit 2,000 where available. Per-task results and its
original manifest are in `n4_regression/`. The consolidated JSON is an exact
aggregation of the per-task output, with a derived hash-bound manifest.

The unweighted mean of `acc,none` is 0.42806 versus the recorded X64 mean
0.4435. This misses the frozen 0.4335 mean floor. LAMBADA is 0.2460 versus
0.2865, a 4.05 percentage-point drop, exceeding the 3-point per-task guard.
These are point-estimate gate failures, not independently verified statistical
significance. The comparison is between separate runs; the source regression
manifest does not pin dataset revisions or the datasets package version. The
unavailable registered BF16 math readout remains an independent limitation.

## X65 QA scoring correction

The original substring check could score a contradictory or unrelated later
mention as correct. For example, the chat output named Earth first and Jupiter
later, and it gave an incorrect count of days before including the digit 7 in
an unrelated list. The revised offline screen matches whole tokens in the
first sentence or line. On the saved 20 QA outputs, base remains 1/20 and chat
changes from 8/20 to 5/20. The rescore and source-file hash are preserved in
`x65_qa_v2_rescore.json`.

This is a conservative exploratory heuristic, not a new registered gate. It can
miss a correct answer in a later sentence and can accept a negated answer.
The historical result remains intact, and human review is needed for semantic
correctness. The revised runner uses a separate output filename and marks its
bars exploratory so it cannot overwrite or silently replace the old result.
