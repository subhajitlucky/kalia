# Wide model supervised transfer

[Private Kaggle version 1](https://www.kaggle.com/code/subhajitlucky/kalia-wide-transfer/versions/1) · [pre-registered decision](../../preregistrations/2026-12-12-wide-transfer.md) · [review](../../research/2026-12-12-kalia-review.md)

Data by Databricks, [Dolly 15k](https://huggingface.co/datasets/databricks/databricks-dolly-15k), [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/). Normalized, deduplicated, filtered and rendered as User and Assistant turns. No downloaded answer text in this report. The four training counts are open QA 2,369, classification 1,408, general QA 1,231, brainstorming 1,136. The corresponding validation pair counts are 90, 43, 45 and 36. The input pipeline yields 500,508 tokens before padding, including 363,674 response tokens plus 6,144 supervised EOS targets. No tokenized prompt is shared across these splits. One of 428 validation answer strings occurs as a training response to a different prompt. Semantic duplicates and pretraining overlap remain possible.

Read each row of scores as mean answer losses for AA, AB, BB and BA, with prompt first. Count a hit if AA + BB < AB + BA. This cancels an unconditional preference for an answer. It measures relative association and cannot establish free generation quality.

From the repository root run `python tools/package_wide_transfer.py /tmp/new-wide-job` to bundle the five allowlisted files in a new folder. The submitted script SHA-256 was `76251520028ae1b062f24c5dc70f9da46acaa56b28da96a90240a76f57a33dc0`. Repacking changes zip timestamps. The extracted inputs of the rebuilt package matched byte for byte. Run `python tools/score_wide_transfer.py docs/results/wide-transfer/transfer.json` to recompute the decision without weights.

## Result · stop scale-up

The [raw report](transfer.json) matched the local reconstruction of all training and validation IDs. The parent SHA-256 is `92e419a249c26758a841baef6356ee49008bdfb9dea4f6ee5a7ef8ba1906606f`. All 384 updates completed. [Recomputed scores](summary.json) use double precision on the saved single-precision row losses.

| Weights | Correct / 214 | Change and paired 95% interval, pp | Answer loss ↓ | WikiText loss ↓ |
|---|---:|---:|---:|---:|
| Parent | 205 | — | 6.1776 | 3.0828 |
| Full update | 213 | +3.74 [1.40, 6.54] | 3.9082 | 3.3306 |
| Midpoint, primary | 211 | +2.80 [0.47, 5.61] | 4.3657 | 3.1205 |

The midpoint regained 0.2101 nats relative to full SFT but remained 0.0377 above the parent, exceeding the allowed 0.03. Both improved brainstorming from 31/36 to 35/36. Open QA rose from 86/90 to 88/90 at midpoint and 90/90 at full. Classification and general QA were already perfect. No category lost matches.

The planned +5 pp gain became impossible with only nine errors left (4.21 pp headroom). This design flaw limits interpretation of the failed accuracy gate. Keep the threshold fixed and retire this matching test as a promotion metric. Most mismatched answers are about unrelated topics. Future evaluation should use same-topic distractors and independently scored generated answers. The retention failure stands separately. No promotion, no further scaling of this recipe.
