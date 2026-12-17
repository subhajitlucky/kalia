# Kalia model review · 12 December 2026

## Decision

Keep the public v0.3.1 text completer. Use the private 150,272,640-parameter wide model as the candidate for broader pretraining. Keep X64 as the comparison for general capabilities. The biggest unresolved question is whether better language modeling translates into accurate answers on unfamiliar prompts. Evaluate that directly before increasing depth or shipping a chat model.

## Post-training result

[All 384 updates completed](../results/wide-transfer/README.md). Full SFT increased answer matching from 205 to 213 of 214 but increased WikiText loss by 0.2478 nats. The midpoint got 211 and increased loss by 0.0377, beyond the 0.03 allowance. The original score left only 4.21 percentage points of headroom for a five-point target. Retire this saturated test, retain the endpoints privately and stop scaling this recipe. The evidence supports improved answer association only.

## What the checkpoints establish

| Branch | Evidence | Limit |
|---|---|---|
| v0.3.1, 58M | Shared validation loss 2.7579, 0.9016 bits/byte | Text completion. Historical nine-task mean 42.58%. |
| X64, 148M | 2.52B continuation tokens, shared loss 2.5906, 0.8469 bits/byte | Historical 44.35% vs 46.8% release threshold. Re-score after the benchmark boundary correction. |
| N4 | 597/600 basic, 8/400 hard math, 100% format | FP32 diagnostic. 18 hard references exceed generation budget. Even recovering 18 adds only 4.5 points. Historical mean 42.81%, LAMBADA down 4.05 points. |
| X65 | Instruction 30%, context 7/29, refusal 5% | Small heuristic screens. Context improvement interval spans zero. |
| Wide | 6.5537 → 3.0828 nats/token on 20 fixed WikiText windows | Different tokenization and corpus. Cannot rank against X64 by those losses. |

Sources are the [X64 log](../results/x64-full/README.md), [diagnostics](../results/2026-12-07-evaluations/README.md), [decisions D122–125](../DECISIONS.md), [geometry comparison](../results/150m-wide-deep/README.md) and [wide continuation](../results/wide-wiki103/result.json). The December 7 note predates the completed N4 regression. The benchmark correction makes the historical comparisons provisional. The public and private repositories were visible under kalia-lm on Hugging Face. No weights were published.

## What happened in the new base

I compared the downloaded [Kaggle source](https://www.kaggle.com/code/subhajitlucky/kalia-150m-wide-wiki103) against the local checkout. All 11 bundled files matched, including model.py and K-Tok. This matters because the local model and pilot files include uncommitted work.

The 24 × 640 model has ten attention heads, two KV heads, a 2,304-wide SwiGLU and a 2,048-token context. It beat 32 × 512 by 0.0937 nats in the paired 100-step pilot. Both got 0/40 raw equation strings. There is no matched deep run at 256.7M tokens. The pilot interval measures within-run window variation only.

The follow-on run added 7,734 × 32,768 = 253,427,712 tokens to 3,276,800 pilot tokens. It processed 2.08 times the 121,752,712-token WikiText-103 training corpus by volume. Sampling permits repeats. WikiText-2 and -103 overlap, so this is a narrow training distribution. The final total is 1.71 tokens per parameter. [Compute-optimal training research](https://arxiv.org/abs/2203.15556) motivates increasing diverse data before increasing parameters. It supplies no guaranteed target score for Kalia.

Three implementation details matter.

1. The [session](../../tools/train_150m_wide_session.py) sets a 6,500-step schedule, 40,000-update ceiling and 310-minute timer. Rewarming at 100 puts the LR floor around absolute step 6,600. Training continued to 7,834. Use one explicit update count for the next comparison and retain the timer only as a safety limit.
2. The four-batch validation log varies from 3.0082 to 3.1288 over the last three readings. Compare the identical fixed windows across checkpoints. Add a second untouched corpus before attributing general improvement. The logged bpb column has no values.
3. [K-Tok](../results/ktok-v0/README.md) learned its vocabulary on v2b, which includes generated text. Wide used random initial model weights and WikiText. Disclose the tokenizer lineage separately. Keep legacy replay out of a strict human-only run.

## What to try, in order

1. **Paired post-training test.** [Registered protocol](../preregistrations/2026-12-12-wide-transfer.md). A short [human-written Dolly](https://huggingface.co/datasets/databricks/databricks-dolly-15k) update and midpoint weight interpolation test whether the update can improve answer assignment while preserving language loss. [Weight ensembling research](https://arxiv.org/abs/2504.10478) suggests a retention hypothesis. Our metric differs from that paper. Cap 0.5 session hours. Two-way matching is easier than writing an answer.
2. **Broaden pretraining.** First compare 25M fresh, provenance-checked English tokens with 25M WikiText replay from the same parent. Pin source revisions, deduplicate documents and exclude evaluation text. Use identical batch, LR, seeds and token counts. Proposed success requires at least 0.02 nats improvement over replay on fresh held-out documents, a paired document interval excluding zero and at most 0.03 WikiText loss increase. At the measured 13.6k tokens/s on dual T4 this costs about 1.02 session hours before setup. One billion further tokens would cost about 20.4 training hours or 21.7 including four 20-minute setup allowances. These are projections with the same throughput, not reserved quota. The 30-hour weekly allocation was unused at initial check.
3. **Test role understanding.** The [shortcut test](../results/n4-shortcut-test/shortcut-results.json) fell from 15/50 to 5/50 groups correct across both role orders and wordings after the last attention edit. Train a separate counterbalanced comparison using swapped names, clause order and more/fewer relations. Hold out whole phrasing families. Require a 10-point gain on all-four accuracy and a positive paired lower bound on fresh groups. Compare at equal tokens. Keep the school exam sealed.
4. **Looped depth.** The previous six-layer two-loop result was 3.5012 against 3.4924. [ARLoop](https://arxiv.org/abs/2611.05234) motivates testing learned routing over depth. First compare 12 shared layers × 2 against 24 unique layers over the same 3.28M tokens per arm. A baseline-rate estimate is 14 minutes sequential at 8,067 tokens/s, excluding setup. Measure actual speed and cache behavior. The current cache eligibility check excludes multiple loops.
5. **Attention changes.** [Moonshot Kimi Linear](https://arxiv.org/abs/2510.26692) uses gated recurrent memory and hybrid attention. [DeepSeek Sparse Attention](https://arxiv.org/abs/2512.02556) targets long-context cost. Profile first. Kalia already stores two KV heads but expands them to ten for attention. At 2,048 tokens a selector keeping 2,048 keys saves no attention work. Cap a future kernel comparison at 15 minutes, require 15% end-to-end throughput improvement at matched memory and validate loss before investing in training.
6. **Direct edits.** [ROME](https://arxiv.org/abs/2202.05262) targets individual factual associations. The project's two attention edits both matched the unedited model at 0/60 on new math questions. Reserve edits for specific facts with paraphrase and unrelated-fact checks. Do not merge incompatible GPT-2 and K-Tok embeddings.

## Release requirements

Freeze dataset revisions, scoring code, tokenizer, precision, generation limits and example IDs. Compare v0.3.1, X64 and any candidate on the corrected nine tasks and preserve predictions for paired intervals. Report the worst task regression and human review of generated answers. Require the 46.8% general threshold and capability regression checks before changing the public base. Keep the math and assistant claims separate.
