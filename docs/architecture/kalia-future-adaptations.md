# KALIA model-intrinsic roadmap

Status: **concept-only, 2026-11-30.** No code is integrated. The 150M weights,
`model.py`, `train.py`, configs and checkpoints are unchanged.

## The filter

Keep only changes that alter the model itself:

- weights and architecture;
- training objective and curriculum;
- a head that is trained into the model.

Park anything that adds an external tool, router, database, memory fabric,
governance layer, or multi-agent wrapper. Those improve the **system**, not the
model.

## Genuinely model-intrinsic

| item | type | why it improves the model | status |
|---|---|---|---|
| **Data scale + curriculum** | data | 10B+ tokens, math/code, replay; the largest lever | **next** |
| **2030 Engram** | architecture | sparse conditional memory trained as part of the weights; knowledge capacity without active FLOPs | concept |
| **2035 adaptive depth** | architecture | halting head + 2–4 loops trained into the model; more compute on hard tokens | concept; our old looped-depth arm was neutral |
| **2080 metacognitive head** | head | calibrated confidence and abstention trained into the model; reliability, not raw capability | concept |
| **2085 self-directed curriculum** | training | the model generates/curates tasks, verifies them, practices and re-tests; improves the model through data | concept |

The only one likely to produce a **large** capability jump is **data scale +
curriculum**. The architecture items are incremental research bets.

## 2030 Engram

A sparse conditional memory table trained as part of the model:

- hash n-grams into a table;
- read a few rows per token;
- gate the read into the residual stream;
- train the table and gate end-to-end.

This is model-intrinsic because the memory is learned weights, not an external
database. It targets the 150M's biggest weakness: knowledge capacity.

## 2035 adaptive depth

A learned halting policy:

- easy tokens exit after the normal block stack;
- hard tokens loop 2–4 times;
- the halting head is trained with the language loss;
- no external controller.

Our earlier fixed-loop depth arm was neutral. Adaptive halting is the untested
part. It is an experiment, not a promised win.

## 2080 metacognitive head

A small head trained on the model's own hidden states to predict:

- correctness;
- confidence;
- whether to abstain.

This improves reliability and calibration. It does not add arithmetic or
knowledge by itself; it is not a substitute for training.

## 2085 self-directed curriculum

A training loop, not a wrapper:

- the model proposes tasks in weak domains;
- a rule-based verifier labels them;
- it practices, consolidates and re-tests;
- no external teacher model.

This is model-intrinsic because the output is new training data and updated
weights.

## Parked: system wrappers

These are **not** model improvements. They are parked until the user explicitly
authorizes a system experiment:

- 2040 neurosymbolic tool use
- 2045 router of specialists
- 2050 external lifelong memory
- 2060 memory fabric and consolidation
- 2065 memory governance
- 2070 memory consensus
- 2075 self-healing memory
- 2090 autonomous tool creation
- 2095 self-repairing tool ecosystem
- 2100 resource governance
- 2105 energy-aware cognition
- 2110 cognitive ecology
- 2115 coalitions
- 2120 coalition memory
- 2125 reputation and trust
- 2130 specialization and trust

They remain in git history. They are not part of the model roadmap.

## Next

**N4: in-model math/code training, no tools.**

- procedural arithmetic + code data;
- full fine-tune or rank-64 LoRA on the frozen 150M;
- 1B tokens ≈ 33 GPU-hours on Kaggle;
- evaluate held-out templates directly, no calculator.

Gate: direct accuracy > 1.25% baseline; target 10–20% on held-out synthetic
arithmetic. If it fails, the 150M capacity is the boundary, not the wrapper.

## Rule

Test only when the user says so. All tests run on Kaggle CPU/GPU/TPU. No local
laptop compute.
