# Amendment 1 — X65 chat data actuals

Registered: **2026-12-06T05:59Z**, before any SFT training step. This amends
`2026-12-06-X65-chat-150m.md` (SHA-256 `632e4a…`) without changing any model
bar, LR, epoch count, or decision rule.

## What changed

The CPU build exposed two facts about the public snapshots that the original
"expected" table did not know:

1. **OASST1 role name.** Prompter messages use `role="prompter"`, not
   `role="user"`. The first build therefore selected zero OASST1 pairs. The
   filter now accepts `prompter` (and `user` defensively).
2. **`reviewed` is absent in this snapshot.** All 88,838 rows have
   `reviewed=None`, so requiring it selects zero rows. The build now includes
   rows with `synthetic=False`, records the `reviewed` flag per row, and does
   not claim review. Human authorship is enforced by `synthetic=False` and the
   source license, not by a review flag the snapshot does not carry.

No model-generated text is included. OASST1 rows are human-written
(`synthetic=False`); Dolly is human-written by construction.

## Frozen data actuals

Built `2026-12-06T05:56:59Z` by `tools/kalia_sft_data_kernel.py` (version 3),
uploaded to `kalia-lm/kalia-sft-data`. Manifest SHA-256 values:

| file | rows | bytes | sha256 |
|---|---:|---:|---|
| `train.jsonl` | 19,375 | 34,631,477 | `eaf0c67ffa72fd3fd979fccb940cecf7dfb30b00333d765d05e923b83b7f2dd6` |
| `val.jsonl` | 1,025 | 1,934,868 | `2204fb4f78b137e5f3795c34731258f02d40279cdf82355b1afc65c873e4ea34` |
| `test.jsonl` | 2,552 | 6,828,307 | `b62f567f664941469f1a8e06b3c84ff5fb5a57e94a625cfda05b2b8492e90aa1` |
| `eval_prompts.jsonl` | 400 | 531,065 | `567999e7af4c2ed641c3ef1062214651f025dffc09be0104ef1a7f9f1e492924` |

By source: train 12,052 Dolly + 7,323 OASST1; val 611 + 414; test 2,137 + 415.
Token stats (train, GPT-2 BPE): mean 177.4, p50 122, p90 390, p99 761, max 1024.
203 over-length rows dropped; 18 exact duplicates dropped; 16 Dolly duplicates
in the first pass.

The expected "~40k train" in the original registration was wrong; the snapshot
supports **19,375**. This is still above the skill's 10k–50k SFT band. No bar
depends on row count.

## Training consequence

The SFT kernel trains **2 epochs** over the frozen 19,375 rows with prompt
tokens masked and assistant-token loss only. At batch 32 effective and ~177
tokens mean, this is ~1,250 optimizer steps; expected well under 1 GPU-hour.
Best-val checkpoint is kept; early stop if val loss rises after epoch 1.
