# KALIA future adaptations — concept roadmap

Status: **concept-only, 2026-11-29.** No module in this document is integrated
into KALIA. `model.py`, `train.py`, the 150M weights, configs and checkpoints
are unchanged. The base stays clean until the user explicitly authorizes a test.

## The rule

We adapt the **principle**, not the scale, and we record it here first:

- a 5M-entry memory, not a petabyte memory;
- a halting head, not a 2065 runtime;
- a Python verifier, not a world model;
- a router of two models, not a planetary ecosystem.

No code is added to the base from this roadmap without a separate,
pre-registered experiment.

## Roadmap

| era | future principle | concept to test later | status |
|---|---|---|---|
| **2030** | Sparse conditional memory (Engram) | 5M-entry hashed n-gram memory, 128-dim, gated read into the 150M | concept |
| **2035** | Adaptive depth / test-time compute | halting head; 2–4 loops on hard tokens, early exit on easy | concept |
| **2040** | Neurosymbolic reasoning | Python/SymPy + unit-test verifier; generate → execute → verify → repair | concept |
| **2045** | Model ecosystems | router: 58M/150M + biology retrieval + math tool + code executor | concept |
| **2050** | Lifelong memory | persistent read/write/forget memory, no base retraining | concept |
| **2060** | Ambient memory fabric | multi-namespace memory, cross-device sync, dedup, local-only shards | concept |
| **2060** | Sleep-cycle consolidation | dedup near-identical memories, merge values, keep most-used | concept |
| **2065** | Federated memory governance | provenance, sensitivity/access control, local-only shards, audit trail | concept |

## What each era contributes

- **2030 Engram** gives memory a sparse, hashed lookup table.
- **2035 adaptive depth** gives the runtime more compute on hard queries.
- **2040 neurosymbolic** gives it exact math/code.
- **2045 ecosystem** gives it a router and specialists.
- **2050 lifelong memory** gives it write/forget and personalization.
- **2060 fabric** gives it namespaces, sync and consolidation.
- **2065 governance** gives it provenance, access control and audit.

## 2065 prediction for a 150M model

A 150M model in 2065 is a **self-governing cognitive cell in a planetary
fabric**:

- 100M+ effective context through hierarchical memory;
- exabyte-scale personal/global memory, editable and auditable;
- lifelong learning with sleep-cycle consolidation and forgetting;
- memory governance: provenance, access control, local-only shards;
- native text/image/audio/video/action/touch;
- tools, verifier, and a learned world model;
- runs in glasses, implants, robots, vehicles, everyday objects;
- 2-bit/4-bit, 100+ tok/s, ambient energy;
- on narrow tasks, roughly **2035-frontier** capability;
- still not AGI, still far below the 2065 frontier.

## 2070 prediction for a 150M model

By 2070, a 150M model is a **cognitive primitive in a self-governing planetary
fabric**:

- 1B+ effective context through hierarchical, federated memory;
- exabyte-scale shared memory with provenance, access control, and audit;
- lifelong learning with consolidation and deliberate forgetting;
- native text/image/audio/video/action/touch;
- tools, verifier, and a learned world model;
- runs in infrastructure, homes, vehicles, robots, glasses, implants;
- 2-bit/4-bit, ambient energy, 100+ tok/s;
- on narrow tasks, roughly **2040-frontier** capability;
- still not AGI, still far below the 2070 frontier.

One line:

> **2026: a model in a chat box. 2065: a self-governing cognitive cell.
> 2070: a cognitive primitive in a self-governing planetary fabric.**

## Status

- This is a **concept document only**.
- The 150M base is clean: no integration, no retraining, no weight changes.
- Any future test requires a separate pre-registration and the user's explicit
  go-ahead.
