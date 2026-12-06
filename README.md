# KALIA

> अथ शब्दानुशासनम्
>
> *"Now begins the discipline of words."* — the opening invocation of Pāṇini's
> Aṣṭādhyāyī, the oldest surviving systematic textbook of language.

A from-scratch ~58M-parameter language model — trained on free Kaggle GPUs with zero
fine-tuning, zero pretrained weights, and zero budget.

The public base learned its weights from initialization. Its training lineage
includes model-generated TinyStories and Cosmopedia data, which is outside the
current no-teacher-text rule for new training. The private X64 depth expansion
inherits that lineage. The public v0.3.1 card describes the merge and serving path.

| release | status | tokens | held-out loss | notes |
|---|---|---|---|---|
| [`kalia-v012`](https://huggingface.co/kalia-lm/kalia-v012) | released | 1.82B | 3.0533 | stopped at 73% of its schedule |
| [`kalia-v020`](https://huggingface.co/kalia-lm/kalia-v020) | released as an experiment | 2.50B | **2.8248** | full 4,770-step schedule, compliance-rebuilt corpus; fails its own registered stability rule |

Both figures are on the **same** held-out set (the compliance-rebuilt `kalia-prep-v2b`),
scored by the same deterministic 100-batch protocol. The 2.4366 that appeared in earlier
releases is v0.1.2 on the *original* held-out set, which the rebuild replaced; the two are
never compared (decision D43).

**Current public base:** v0.3.1 — 57,856,256 parameters, held-out loss
**2.7579**, **0.9016** bits-per-byte. **Capability releases:** the
[v0.4.0/v0.4.1 edit compiler](docs/releases/v040-x43-edit-compiler.md) LoRA
packs (1,413,120 parameters); the v0.5.x vision line — draw (v0.5.0/v0.5.1),
see (v0.5.2), compose unseen combinations (v0.5.3), and the corrected
see→draw→see loop ([v0.5.4](docs/releases/v054-vision-cycle.md), held-out
**0.930** exact); the v0.6.x audio line (v0.6.0 six-command ear, v0.6.1
real 12-word speech, **0.856** test); the
[v0.8.0 visual imagination toy](docs/releases/v080-imagine.md) — morph, dream
and word-guided scene edits (morph endpoints **0.917**, edit survival
**0.958**, dream survival **1.000**); and the
[v0.10.0 self-verifying generation](docs/releases/v0100-selfverify.md) — 8
candidates, the model's own captioner selects (64×64 **0.953**, 32×32
**0.991**); and the
[v0.11.0 constraint-satisfying generation](docs/releases/v0110-constraints.md)
— 12 compositional constraints, 64 candidates, **0.993** success, **0.972**
classifier agreement. The base model and the five-task zero-shot suite are
unchanged.

**X56 chat probe (2026-11-08, null):** a from-scratch rank-32 LoRA on 100k
synthetic instruction/dialogue records learned the chat format (0.998), the
refusal keyword (1.0) and 2-turn memory (0.717), but failed arithmetic (0.247),
word manipulation (0.067), context QA (0.000) and held-out instructions (0.35).
No chat release; the 58M base + LoRA is capacity-limited for this suite. The
adapter and `chat.py` remain a research preview.

**X58 64×64 vision probe (2026-11-09, mixed):** the three-object 64×64
captioner passed held-out **0.997** / seen **0.999**, but the 3.75M diffusion
reached only **0.695** exact on generated scenes (bar 0.80). No 64×64 release;
the 32×32 v0.8.0 toy stands. The bottleneck is diffusion capacity, not the
captioner.

**X59 64×64 capacity test (2026-11-09, still short):** the 8.7M U-Net
(96/192/384 + 8×8 attention) reached **0.758** generated exact vs the 0.80 bar,
up from 0.695 at 3.75M. Capacity helps but does not clear the bar; no 64×64
release, v0.8.0 stands.

**X63 two-reader probe (2026-11-09, null):** a second ViT-style captioner
(held-out **0.995**) ensembled with the CNN reader did not improve selection
(0.9556 → **0.9545** max / **0.9586** mean; oracle 0.9939). The readers’ errors
are correlated; the verifier–judge gap is a shared-bias boundary. No v0.12.0.

**The full record — method, results, strong points, weak points, and every failure — lives
in the repository:** the first-release summary in [`docs/SYNTHESIS.md`](docs/SYNTHESIS.md),
the dated journal, the decision ledger, the incident record, the hash-anchored
pre-registration ledger, and the machine-readable run results.

Every weight in KALIA is learned by this project's own training run; nothing is borrowed
from another model.

## Spec

| Field | Value |
|---|---|
| Parameters | 57,856,256 |
| Layers / heads | 10 / 8 |
| Embedding dim | 512 |
| Context length | 1,024 tokens |
| Vocabulary | 50,257 (GPT-2 BPE) |
| Architecture | Pre-norm decoder-only: RMSNorm, SwiGLU, RoPE, QK-Norm, logit soft-cap (τ=30), weight tying, no biases |
| Optimizer | Muon (Newton–Schulz) on hidden matrices; AdamW for embeddings/head/norms |
| Schedule | Cosine with warmup, 4,770 steps (~0.5M tokens/step) |
| Training hardware | Kaggle free tier: 2× NVIDIA T4, ~30 GPU-hours/week |
| Training data | 2.4B tokens, 60/20/15/5 — FineWeb-Edu (ODC-By-1.0) / TinyStories (CDLA-Sharing-1.0) / Cosmopedia v2 (Apache-2.0) / permissively-licensed Python |

Full per-source licensing analysis, including what may and may not be redistributed, is in
[`docs/legal/training-data-licence-matrix.md`](docs/legal/training-data-licence-matrix.md).

## Results

**Held-out loss, v0.1.2 → v0.2.0** — same weights protocol, same held-out set, only the
corpus changed: **3.0533 → 2.8248, a 0.2285-nat improvement**, 4.6× the pre-registered
0.05-nat bar. 0.9992 → **0.9244** bits-per-byte.

**Zero-shot accuracy** (lm-eval 0.4.9, 0-shot, **2,000 samples**; the 2026-10-21
re-measurement of both checkpoints in one CPU session). `z` is the paired difference
over its combined standard error; at this sample size ~1.0–1.4 pp is one standard
error:

| task | v0.1.2 | v0.2.0 | Δ (pp) | z |
|---|---|---|---|---|
| PIQA | 59.63 | 61.37 | +1.74 | 1.08 |
| HellaSwag | 35.60 | 35.60 | 0.00 | 0.00 |
| WinoGrande | 50.28 | 50.75 | +0.47 | 0.24 |
| LAMBADA | 25.15 | 23.90 | **−1.25** | −0.92 |
| ARC-Easy | 45.95 | 46.40 | **+0.45** | 0.29 |

**No movement reaches 2σ.** The registered 500-sample stability rule failed on both
ARC-Easy and LAMBADA; at 2,000 samples the ARC-Easy regression did **not** replicate
(+0.45, z=0.29), and only LAMBADA is outside the 1.0 pp allowance (−1.25, z=−0.92).
v0.2.0 remains an experiment release, not a promotion, but the story is now **one
edge-of-the-rule regression**, not two. The 500-sample numbers remain in the record
with their ~2 pp error; the higher-resolution result is in
`docs/eval/2026-10-21-v020-bench-pair-2k.md`.

> An earlier version of this section claimed "three of the five movements are smaller than
> the measurement's own noise", and carried per-task `σ` of 0.3–1.7 that matched neither the
> sentence beside it nor D45's measurement. Corrected 2026-10-18 by a whole-record audit.
> The 2026-10-21 2,000-sample run then showed that the 500-sample ARC-Easy −3.80 was noise.

**What the loss/accuracy split means.** Changing the data moved loss by 0.2285 nats;
at 2,000 samples it moved no task by more than +1.74 pp and regressed LAMBADA by
−1.25, with no 2σ accuracy movement. When loss improves and accuracy does not follow,
the problem is the data, not the capacity or the method. The earlier claim that the
corpus cost 3.8 points on ARC-Easy is retracted — that was a 500-sample artifact.

**The architecture ablations produced nothing (D48).** Seven micro-arms were run on a
30M budget. The best of them — a static learned per-channel modulation, X20 — looked
like the project's largest result ever at −0.1358 nats, and beat a data-dependent gate
that actually reads its input. It was replicated at two fresh seeds and **inverted to
+0.0516, worse than control** (X21, R-1/R-2/R-4 all fail).

The replication also produced the number the project never had: **the control's own
spread**. Two independent sessions at seed 1337 agree to 0.0018, so the machine is not
the variable — but fresh seeds 1338/1339 come in ~0.11 nats higher. That baseline spread
**exceeds X18's entire −0.0436 "effect"** and X19's −0.0018 by an order of magnitude.
Every single-seed delta in this project was read against a baseline that was never
measured. They were all noise, and the ranking between them was an artefact of
comparing noise to noise. **No architecture arm may be run from one seed again.**

**Micro-ablations** (30M params, equal tokens, equal seed, step-700 val loss):

| Arm | Val loss |
|---|---|
| AdamW | 3.8041 |
| Muon | 3.5937 |
| Muon + QK-Norm + soft-cap | **3.5103** |

Muon beat AdamW by 0.21 nats; QK-Norm plus soft-cap a further 0.08. LR 0.02 was optimal
across a 4-point sweep. At full scale the Muon model passed the AdamW baseline's *final*
loss using ~23% fewer tokens (3.2214 @ step 1730 vs 3.2702 @ step 2250).

## What failed, and what it taught

Negative results are published with the same prominence as wins. That is decision D42, and
it is the reason this repository is worth reading.

| What | Result | What it taught |
|---|---|---|
| Reversal training (X16) | **Rejected.** Both pre-registered bars missed on both seeds — the entry-exit gap got *worse* | Reversing chunk order does not teach token-level entry. The gap is architectural, confirmed at 5.1 nats at 30M, not an undertraining artifact |
| Gated residual (X18) | **Not attributable, and the attribution was backwards in an earlier draft of this file.** The gain is real (4.4× the bar) but the learned gate never opened — 0.0192 against a 0.05 bar, and only 5e-06 of variation in response to its input. Deleting the gate *destroys* the gain (D46: branch norm alone 4.7680 against control 4.7662), and deleting the input dependence entirely *beats* it (X20, −0.1358) | The effect is a learned **static** per-channel modulation, not the data-dependent read the technique claims. Its documented init was also dead code, silently overwritten by the global re-init. Superseded on 2026-09-29: X20's larger effect inverted under replication (X21), which closed the architecture line (D48) |
| Document masking (X17) | Implemented and pre-registered, not yet run | — |
| Licence audit (I16) | **41.7% of the code corpus is under non-permissive licences (39.5% GPL-family).** The filter existed and was tested — it landed 40 minutes *after* the corpus that needed it | A green test on a filter that ran on the wrong side of a timestamp reads exactly like safety |
| Dataset publishing (I17) | The Kaggle publisher defaults to `--dir-mode skip`, so the code dataset shipped with no configs, no eval folder, and no JSON at all | Every upload reported success. Assert the interface, then trust it |

**Two measurement mistakes were our own.** A corpus rebuild silently replaced the
held-out set, making a healthy run look 0.74 nats worse (D43). And two pre-registered
accuracy thresholds — 0.5 pp and 1.0 pp — sat *below* the ~2 pp standard error of the
benchmarks they were read from, so one of them passed on noise alone (D45).

## After the first release

Training and research have continued in public; the chapter-by-chapter record is in the
journal. In brief:

- **A mixture policy (X26)** that re-weights sources by their loss drifts to the easiest
  data and costs 0.018 nats held-out — replicated, and halved by an improvement-aware
  objective that still does not stop the drift.
- **Recitation orders (X28–X29):** four Vedic pāṭha schedules as replay orders gave a clean
  val staircase (uniform < krama < jata < ghana, ~0.02-nat rungs) and a monotone retention
  ladder — structure costs, in proportion to its depth.
- **Test-time training (X25)** closed as a null. The entity-consistency **holdout** found the
  recorded +0.061 was circular: the honest held-out half is **+0.011 [−0.007, +0.032]**, while
  coverage survives (oracle 0.0618 against greedy's 0.0170).
- **The 58M measurement floor:** the control's own seed spread (0.2892 nats, 2.5× the 30M
  spread) stopped micro-scale architecture and data claims; the programme pivoted to
  inference-time levers and full-scale data changes.

## Repository layout

```
kalia/
  model.py               # RMSNorm, SwiGLU, RoPE, attention, QK-Norm, doc masking, GPT
  data.py                # memory-mapped token dataset, document masks, replay mixture
  mixture.py             # per-source sampling + held-out per-source loss (Kautilya arm)
  configs/kalia-kautilya.yaml  # the arm, diff-locked to kalia-v020.yaml
  prepare.py             # tokenize text sources into uint16 .bin shards (licence filter)
  prep_longform.py       # document-length probe per source
  mix_bins.py            # blend shards into a training mixture
  train.py               # resumable, time-budgeted, DDP training loop
  ablate.py              # sequential micro-ablation runner (+ Abhimanyu-gap readout)
  optim.py               # Muon / Muon+ / AdamW hybrid optimizer
  sample.py              # generate text from a checkpoint
  serve_kalia.py         # OpenAI-compatible server + browser playground
  web/playground.html    # the page served at /
  retrieval.py           # lexical BM25 lookup: the model reads what it cannot store
  best_of_n.py           # sample N continuations, rank by the model's own log-prob
  entity_decode.py       # sample N continuations, keep the one that keeps its characters
  eval_bench.py          # zero-shot suite via lm-evaluation-harness
  eval_val.py            # deterministic held-out loss (the registered primary metric)
  eval_reversibility.py  # entry-exit asymmetry (Abhimanyu gap)
  eval_probes.py         # frozen 27-prompt probe suite
  gate_probe.py          # Gated Residual gate statistics (mean and dispersion)
  lambada_loader.py      # serve LAMBADA to lm-eval without its dead loading script
  forgetting_probe.py    # continual-learning retention ledger
  audit_licences.py      # per-file licence audit
  tools/                 # dataset publisher, model exporter, figure + notebook builders
  configs/               # the real model config + micro-* ablation arms
  notebooks/             # Kaggle kernels: prep, train, ablate, benchmark, evaluate
  kaggle/                # kernel metadata for each v0.3.0 step, one kernel per step
  docs/results/         # experiments.json + archived raw logs: every run, machine-readable
  test_*.py              # the test suite, flat at the repo root
  docs/SYNTHESIS.md      # the whole record in one document
  docs/journal/          # dated engineering journal
  docs/DECISIONS.md      # the decision ledger
  docs/research/         # technique surveys with honest prior-art verdicts
  docs/preregistrations/ # hash-anchored pre-registrations + LEDGER
  docs/legal/            # training-data licence matrix
  docs/serve/            # local serving + Open WebUI guide
  docs/public/           # model cards, publish checklist,
                         #   and portfolio-full-build-log.md — the whole story,
                         #   chapter by chapter, from the first build to the audit
```

## Local quickstart

Heavy work belongs on Kaggle. The laptop runs the test suite and nothing else.

```bash
python -m venv .venv && . .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q
python tools/check_notebooks.py   # static-checks every notebook before spending quota
python tools/collect_results.py --check   # results data still matches its logs
python tools/audit_claims.py --check      # public documents still say what the record says
```

CI runs all five of those on every push. The last one exists because the
2026-10-18 audit found nine defects in the public documents — a card calling a
training prefix "held-out", the README attributing X18 backwards, a licence
matrix denying a redistribution it also records — and no two in the same place.
Each rule in it names the defect it prevents; `--check` fails the build when a
published claim and the record disagree.

Two rules this repository learned the hard way, both enforced by tools rather than by
convention:

- **Never download large artifacts to the developer machine.** Measure on a Kaggle CPU
  kernel, which costs neither GPU quota nor bandwidth. `tools/publish_code_dataset.py`
  and `tools/publish_model_card.py` verify by round-trip for the same reason: a remote
  write that reports success is not evidence the write landed.
- **Never add a commit trailer.** This repo's history carries none. See
  [`docs/COMMIT_CONVENTION.md`](docs/COMMIT_CONVENTION.md).

## Talk to it

The base model is a **text continuer**, not an assistant. We ship a small local
harness that does not touch a checkpoint:

```bash
pip install -r requirements-serve.txt
python serve_kalia.py --models kalia-v031
```

Then open <http://127.0.0.1:8000/>. For the private 150M research base:

```bash
export HF_TOKEN=...
python serve_kalia.py --models kalia-v031,kalia-v150
```

The same process exposes an OpenAI-compatible API at `/v1`, so Open WebUI can
connect to it. The model is unchanged; the harness is a door, not a capability
release. The X56 chat adapter remains a null research preview.

- [Serving guide](docs/serve/README.md)
- [Open WebUI setup](docs/serve/open-webui.md)
- [Why it will feel small](docs/serve/README.md#what-it-will-feel-like)

## Kaggle runbook

1. `notebooks/kalia-prep*.ipynb` (CPU) → `Save Version` → `Output` → `Create Dataset`
   (private). This is the tokenised corpus.
2. `notebooks/kalia-train-v020.ipynb` (GPU T4 ×2, Internet on, `HF_TOKEN` secret) →
   leave `RESUME = True` to require the Hub checkpoint for an existing run.
   Set `RESUME = False` only for a deliberate fresh run with a new output target.
3. `notebooks/kalia-v020-final-eval.ipynb` (CPU) → the registered final evaluation.
4. `tools/publish_model_card.py` → the model card, verified by downloading it back.

`train.py` writes periodic checkpoints and a final checkpoint. Recovery resumes
from the last successfully saved checkpoint and fails if the requested checkpoint
is unavailable.

For the registered N4 readout and Kaggle Secrets setup, see
[the N4 handoff](docs/eval/n4-v2-handoff.md).

## Version history

- **v0.1.0** — baseline: AdamW, RoPE, SwiGLU, RMSNorm, fp16, T4×2. Final val 3.2702.
- **v0.1.1** — Muon for hidden weight matrices. Micro-ablation at equal tokens:
  3.5937 vs 3.8041, a 0.21-nat win.
- **v0.1.2** — QK-Norm + logit soft-cap (τ=30). Micro-ablation 3.5103, 0.29 vs baseline.
  Stopped at step 3,478 of 4,770 on quota with the plateau documented. First public release.
- **v0.2.0** — compliance-rebuilt corpus, same recipe, full 4,770 steps. Val 2.8248
  (−0.2285 nats vs v0.1.2 on the same yardstick). The registered 500-sample evaluation
  failed stability on ARC-Easy and LAMBADA; at 2,000 samples only LAMBADA is outside
  the 1.0 pp allowance (−1.25), no movement reaches 2σ, and the ARC-Easy regression
  did not replicate (+0.45). Held as an experiment, not promoted.
- **v0.3.0** — *not* a new base. The first **continual update** of v0.2.0: new corpus, the
  learning rate re-warmed and re-decayed, old data replayed, and no restart from scratch.
  With 30 GPU-hours a week, that is the only way this model improves at a rate worth
  having — and the replay ratio has to be measured at 58M rather than inherited, because
  published replay results stop at 0.6B backbones.
- **v0.4.0** — possible base rebuild, only if instance-level data selection proves the
  mixture is the binding constraint.

## License

Code: MIT (see `LICENSE`). Model weights: Apache-2.0.

The full 2.4B-token training mixture is **not** redistributed. The four equalised
per-source shards and the pinned probe set that the continual-update experiments
are scored against (~498M tokens) **are** published in the
[`kalia-v020`](https://huggingface.co/kalia-lm/kalia-v020) repo, hash-pinned in
`corpus/manifest.json`, with the sources' attribution; the v0.2.0 corpus is
licence-clean by construction. The recipe, manifests and filter ship here too and
regenerate the full corpus from the same upstream data, since every source is
public — but **the recipe pins no upstream dataset revision** (`prepare.py`
calls `load_dataset` unpinned), so a rebuild run later may not be byte-identical
to v0.2.0's corpus. Recorded as open in the 2026-10-17 review. The v0.1.2 code
slice is **never** released — it was built without a licence check and is 41.7%
non-permissive (39.5% GPL-family). That is disclosed on the v0.1.2 card rather
than quietly fixed.
