# KALIA

KALIA is a small language model trained from scratch on free Kaggle GPUs with zero budget for compute. The public **58M-parameter** model completes text. A private **148M-parameter** research branch tests what additional depth and targeted training can teach the same model family.

[Public weights](https://huggingface.co/kalia-lm/kalia-v031) · [Training results](docs/results/x64-full/README.md) · [Experiment decisions](docs/DECISIONS.md)

```mermaid
flowchart LR
    A["v0.3.1 · public base<br/>10 layers · 58M"] -->|Depth expansion and continued training| B["X64 · research base<br/>38 layers · 148M"]
    B -->|Math and code training| C["N4 · math specialist"]
    B -->|Supervised chat training| D["X65 · chat experiment"]
```

### Measured results

| Checkpoint | Held-out loss ↓ | Bits per byte ↓ |
| --- | ---: | ---: |
| v0.2.0 · earlier release | 2.8248 | 0.9244 |
| **v0.3.1 · current public base** | **2.7579** | **0.9016** |
| X64 · private research base | 2.5906 | 0.8469 |

All three use the same held-out corpus. X64 has 8 attention heads, a width of 512 and a 1,024-token context. It processed 2.52B tokens during continued training. Its historical nine-task benchmark comparison remains provisional after a [scoring correction](docs/DECISIONS.md#d125--benchmark-boundary-correction-and-distributed-evaluation).

On the [FP32 arithmetic diagnostic](docs/results/2026-12-07-evaluations/README.md), N4 answered **597/600 basic** and **8/400 hard** questions correctly. Separate experiments cover [visual generation](docs/releases/v080-imagine.md), [learned weight edits](docs/releases/v040-x43-edit-compiler.md) and [constraint checking](docs/releases/v0110-constraints.md).

### Run the public model

From the repository root, in a Python virtual environment:

```bash
pip install -r requirements-serve.txt
python serve_kalia.py --models kalia-v031
```

Open the [local playground](http://127.0.0.1:8000/). The server also exposes an OpenAI-compatible API at `/v1`. [Serving guide](docs/serve/README.md)

### Reproduce and inspect

[Model implementation](model.py) · [Training loop](train.py) · [X64 configuration](configs/kalia-v150-session.yaml) · [Kaggle runbook](docs/plans/2026-11-14-x64-full-run.md)

Code is [MIT licensed](LICENSE). Public model weights use Apache-2.0. The training lineage includes model-generated TinyStories and Cosmopedia data. Selected corpus shards are published, and rebuilding the full corpus can differ because upstream revisions were unpinned. [Data provenance](docs/legal/training-data-licence-matrix.md)
