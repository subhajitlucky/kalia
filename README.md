# KALIA

KALIA is a small language model trained from scratch on free Kaggle GPUs with zero budget for compute. The public **58M-parameter** model completes text. A private **148M-parameter** research branch (X64) tests what additional depth, high-quality data and targeted training can teach the same model family.

[Public weights](https://huggingface.co/kalia-lm/kalia-v031) · [Consolidated plan](KALIA_PLAN.md) · [Experiment decisions](docs/DECISIONS.md) · [X64 training results](docs/results/x64-full/README.md)

```mermaid
flowchart LR
    A["v0.3.1 · public base<br/>10 layers · 58M"] -->|Depth expansion and continued training| B["X64 · research base<br/>38 layers · 148M"]
    B -->|Math and code training| C["N4 · math specialist"]
    B -->|Supervised chat training| D["X65 · chat experiment"]
    B -->|Continued pretraining on Kalia-Advanced-v1 · in progress| E["X64-Advanced<br/>500M new tokens · 3 resumable sessions"]
```

### Measured results

| Checkpoint | Held-out loss ↓ | Bits per byte ↓ |
| --- | ---: | ---: |
| v0.2.0 · earlier release | 2.8248 | 0.9244 |
| **v0.3.1 · current public base** | **2.7579** | **0.9016** |
| X64 · private research base | 2.5906 | 0.8469 |

All three use the original held-out corpus. X64 has 8 attention heads, a width of 512 and a 1,024-token context. It processed 2.52B tokens during continued training. Its historical nine-task benchmark comparison remains provisional after a [scoring correction](docs/DECISIONS.md#d125--benchmark-boundary-correction-and-distributed-evaluation).

On the [FP32 arithmetic diagnostic](docs/results/2026-12-07-evaluations/README.md), N4 answered **597/600 basic** and **8/400 hard** questions correctly. Separate experiments cover [visual generation](docs/releases/v080-imagine.md), [learned weight edits](docs/releases/v040-x43-edit-compiler.md) and [constraint checking](docs/releases/v0110-constraints.md).

### Recent research status

- **Phase 1C curriculum:** 8 reviewed/audited elementary and reasoning streams (1.6M records, 166M tokens); independent audit passed.
- **Phase 2/3/4 confirmation:** procedural curriculum and direct-answer/answer-masked fixes failed fresh pre-registered confirmation gates (empty/repeated-answer collapse and sensitivity/shortcut guards). X64 was retained rather than promoted.
- **Kalia-Advanced-v1 (completed, not promoted):** 500M-token GPT-2 corpus built from FineWeb-Edu (420M tokens, educational score ≥4) and verified math/STEM/proofs/textbooks (80M tokens), with 1.79M held-out validation tokens and a 1.32M-window evaluation-exclusion index. Three dual-T4 sessions completed continued pretraining from frozen X64 to step 5,800. Fixed-window val 2.9413→2.9353 (interval includes zero); English 4.5071→4.4964; Phase 3/4 confirmation answer NLL regressed by ~0.32 nats on both suites. Corrected nine-task evaluation: **v0.3.1 0.4258, X64 0.4435, Advanced-v1 0.4310** mean accuracy (X64 +1.77 pp over v0.3.1; Advanced-v1 −1.25 pp vs X64). **Decision: retain v0.3.1 public and X64 private; close free-tier 150M training.** [Plan and result](docs/plans/2026-12-17-kalia-advanced-v1.md) · [Corrected nine-task report](docs/results/corrected-9task/README.md) · [Advanced-v1 evaluation](docs/results/kalia-advanced-v1/eval.json) · [Dataset manifest](docs/results/kalia-advanced-v1/manifest.json) · [Phase 3 report](docs/results/x64-phase3/report.json) · [Phase 4 report](docs/results/x64-phase4/report.json).

### Run the public model

From the repository root, in a Python virtual environment:

```bash
pip install -r requirements-serve.txt
python serve_kalia.py --models kalia-v031
```

Open the [local playground](http://127.0.0.1:8000/). The server also exposes an OpenAI-compatible API at `/v1`. [Serving guide](docs/serve/README.md)

### Reproduce and inspect

[Model implementation](model.py) · [Training loop](train.py) · [X64 configuration](configs/kalia-v150-session.yaml) · [Advanced-v1 training config](configs/kalia-v150-advanced.yaml) · [X64 Kaggle runbook](docs/plans/2026-11-14-x64-full-run.md) · [Advanced-v1 plan](docs/plans/2026-12-17-kalia-advanced-v1.md) · [Advanced-v1 dataset builder](tools/advanced_v1_build.py) · [Advanced-v1 baseline evaluator](tools/advanced_baseline_cpu.py)

Code is [MIT licensed](LICENSE). Public model weights use Apache-2.0. The training lineage includes model-generated TinyStories and Cosmopedia data. Selected corpus shards are published, and rebuilding the full corpus can differ because upstream revisions were unpinned. [Data provenance](docs/legal/training-data-licence-matrix.md)
