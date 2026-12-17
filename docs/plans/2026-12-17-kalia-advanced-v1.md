# Kalia-Advanced-v1 · 150M X64 continuation plan · 17 December 2026

**Authority.** The user asked for a decisive effort to improve the 150M model with a strong architecture and advanced dataset, after Phase 3/4 negative confirmations. This is a new training track; prior X64 is preserved and remains the release reference.

## Decision

1. **Base and architecture: continue `X64` (147,803,904 parameters, 38 × 512, GPT-2 BPE, RoPE, RMSNorm, SwiGLU, QK-Norm, logit soft-cap 30, tied embeddings, Muon + AdamW).**
   - Rationale: X64 has 2,517,106,688 pretraining tokens and is already near the 46.8% nine-task threshold (recorded 44.35% before benchmark re-scoring). A random-init 149M GQA model from `docs/architecture/kalia-v150.md` needs 1T tokens to be competitive; 28–120 GPU-hours gives only ~0.7–2.9B tokens, so starting from scratch would be a weaker model. Architecture changes that failed matched controls (loops, memory) remain off.
   - Preserve X64 weights and configuration; save all continued checkpoints separately.

2. **New dataset: Kalia-Advanced-v1, 500M GPT-2 tokens.**
   - **420M FineWeb-Edu** (`HuggingFaceFW/fineweb-edu`, revision `87f09149ef4734204d70ed1d046ddc9ca3f2b8f9`, sample/10BT, `int_score >= 4`, `language_score >= 0.9`, length filters; ODC-By).
   - **80M verified math / STEM / proofs / textbooks**: existing audited stage-five and Phase 1C training shards only (OpenStax texts, Metamath, strict Lean, exact English worked math, procedural algorithms/robotics/math/logic). No Cosmopedia, TinyStories, teacher outputs, external weights or distillation.
   - Python-Edu was inspected and rejected before use because the public parquet contains S3 metadata paths without file contents, not usable text.
   - Held-out validation mixture (~1.82M tokens): FineWeb-Edu hash holdout ~1.5M plus existing source dev slices ~0.32M.
   - 13-token exclusion index over Phase 1/3/4 evaluation references, all existing development shards, and full pinned WikiText-103 validation/test tokens. Rejected documents are counted; train/val hashes and source revisions are recorded. 40 review excerpts per new source are emitted privately.

3. **Continued pretraining recipe.**
   - Start from frozen X64 checkpoint hash `29f67da8…`; train with `configs/kalia-v150-advanced.yaml`: Muon 0.01 + AdamW 3e-4 continued cosine from absolute step 4801 to 5800, floor 0.1, batch 2 × 128 × 1024 × 2 T4 = 524,288 tokens/step, update budget 999 steps = 523,763,712 tokens (~1.05 epochs of 500M corpus), `rewarm:false`, 201 step-equivalent warmup already past.
   - Save checkpoints every 20 minutes, evaluate on held-out `val.bin` every 250 steps, preserve data cursor/RNG/optimizer state, stream logs, stop on nonfinite loss.
   - Training runs in resumable sessions of at most ~5 hours from the pinned dataset kernel; each session uploads its checkpoint to Kaggle output and the next session resumes from it. No release or change to X64.
   - Gates for keeping a checkpoint: finite losses, validation improvement on held-out mixture, and later English retention check (Phase 1 passages, ≤+0.03 nats/token vs X64) plus fresh generated-answer evaluation. Keep X64 if regressions occur.

## X64 fixed-window baseline (17 December 2026)

CPU baseline kernel `subhajitlucky/kalia-advanced-v1-baseline` v1 completed in 517.6 s. On 100 fixed evenly spaced held-out `val.bin` windows, original X64 loss is **2.9413 nats/token (SE 0.0450)**; Phase 1 English retention baseline is **4.50713 nats/token (SE 0.02632)**, matching the historical score. Per-window and per-passage losses are in `docs/results/kalia-advanced-v1/baseline.json` for paired comparison with the continued checkpoint.

## Expected scope

At the measured X64 rate (~6.7k tokens/s on dual T4), 500M tokens is about 20.7 training hours. The first session is intentionally bounded to the free-tier quota; additional quota/sessions extend only after held-out validation improves.
