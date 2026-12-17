# Kalia four-week training ledger

**Steps 1–4 complete. Step 4 used T4 and CPU. The [consolidated plan](../../../KALIA_PLAN.md) supersedes the proposed order below. The Wide loop requests were withdrawn. The X64 loop ran on CPU. Scheduled work remains paused.**

Window begins 2026-12-12 13:02 UTC. Stop by 2027-01-09 13:02 UTC. Maximum 120 Kaggle GPU quota hours over 4 weeks, no paid service, no account duplication. Quota at start 29.93h available. Keep at most one active run. Reserve each entire timeout before launch and reconcile from Kaggle status and quota after completion. On uncertain metering keep the conservative reservation. Do not carry unused weekly quota forward. Stop for insufficient data, unsafe provenance, unresolved failures, user cancellation or budget exhaustion.

| Run | Result | GPU hours reserved |
|---|---|---:|
| kalia-wide-edu-2013/1 | CPU, 67,109,038 tokens rejected before training due to stricter requirements | 0 |
| kalia-wide-edu5-2013/1 | rejected for size and quality | 0 |
| kalia-wide-academic-v1/1 | 4,194,379 tokens. 40 sampled titles and excerpts show substantive research, occasional typos and TeX retained. Use only for pilot. | 0 |
| kalia-wide-merge-pair/1 | complete, selected 75% Wide plus 25% SFT | 0.50 |
| kalia-wide-loop-pair/1 | no output, still queued, removed after backing up identical code | 0 |
| kalia-wide-loop-gate/1 | withdrawn while queued, no training. Same job.py SHA-256 5167d34d152f9cae50478a0e184cbec952ed5a12e51a6ab2b5d76358b0c43fab | 0 |
| kalia-x64-consolidate/1 | CPU complete. Four hashes verified. Math-focused candidate retained for comparison. | 0 |
| kalia-foundation-screen/1 | Step 2 complete. Neither challenger qualified. Original X64 remains reference. | 0 |
| kalia-x64-retrofit/1 | withdrawn while queued, backed up and verified, no output | 0 |
| kalia-x64-retrofit-cpu/1 | completed, identity verified, loop passed twice and memory rejected | 0 |
| kalia-x64-recipe-pilot/1 | import failure before training, 13s logged, conservatively charged | 1.00 |
| kalia-x64-recipe-pilot/2 | complete, none met retention | 1.00 |
| kalia-x64-retention/1 | withdrawn while queued after backup, no output | 0 |
| kalia-x64-retention-cpu/1 | complete on CPU, 1e-5 selected, original restored | 0 |

## Archived order of work

1. Finish the loop screen. Before further architecture spending compare the 2.517B-token X64 base against the selected Wide merge on identical held-out texts using bits per UTF-8 byte and matched generated-answer prompts. X64 is the original mature reference and must remain intact. It is private at kalia-lm/kalia-v150-run, revision 1248370c1c42fed1d62c676123cc81ac6ba1b114, checkpoints/ckpt.pt SHA-256 29f67da88e66157c1d6910741876e82a071391e22ec3f123d4a6a39b7091e6d3. Never embed secrets in notebook source. Do not infer a winner by comparing different tokenizers' losses. Confirm a single parent before longer training. If X64 wins, check provenance constraints and explicitly document the legacy v2b generated-text issue before proceeding. Test conditional bigram memory separately on matching batches. Replicate only gains. Keep all experiments off the release branch. Check the pre-registration for each gate.
2. Use one active model and evaluate high-quality data mixtures sequentially against fixed held-out sets, preserving a fresh held-out shard. Inspect source revisions, licenses, quality samples, duplication across shards and eval contamination before scaling. Use fresh advanced textbook, scientific, mathematical and technical material. Never backfill shortfalls with a lower grade, generated prose or repeatedly recycled samples. Keep the current baseline if architectures miss.
3. Continue from the best validated base in resumable sessions of at most 5 hours. Preserve data cursor and optimizer state, write periodic checkpoints, measure held-out loss per source, and save independent generations. Test at 1B total before extending. Reserve time for evaluation rather than spend to the cap. Retain original parent and last good state after any failed check.
4. Evaluate generated answers with unseen wording and corrected nine-task scoring. Test KDA or sparse attention only after profiling a real long-context bottleneck. Use the 46.8% general threshold plus task regression checks. No public release, external messaging or changes to existing HF repositories.

## Archived execution notes

The single active checkpoint is [merged.pt on private Kaggle](https://www.kaggle.com/code/subhajitlucky/kalia-wide-merge-pair/output) with its digest in active.json. Original files remain recoverable. The 25% update includes information already inherited from the Wide pilot. No early weights were averaged back. X64 family 38 × 512 and GPT-2 IDs cannot be averaged into 24 × 640 K-Tok weights. The separate Deep pilot has a different shape and no transfer evidence. Do not average tensors just because their shapes happen to agree.

The withdrawn job produced no metrics. For a future approved run, retrieve its JSON after completion and run `python tools/score_wide_pair.py docs/results/wide-research/loop.json`. Only the new module is trained. If the loop misses, leave it disabled. Prepare the next independent memory screening bundle with `python tools/package_wide_research.py memory /tmp/new-private-memory-job` using a fresh folder. Verify the metadata and source hashes. Use explicit NvidiaTeslaT4 and 1800 second timeout after confirming quota, no other active jobs, and reserving time. Keep the next job separate from the base weights. Both module screens use the same pilot examples for comparability. Exclude these development windows from fresh training-token counts. The corrected academic split uses the second 128 items for architecture screening. Do not scale the research-abstract sample by replaying it.
