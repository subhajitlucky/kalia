# Wide transfer pilot · 2026-12-12

Before submission, freeze the following decision. Does retaining half the original weights after answer-only supervised tuning improve answer matching over the original while limiting language loss? Primary arm is 50% linear interpolation with the step 7834 WikiText checkpoint. Compare full SFT descriptively. No arm selection after viewing results.

Use tools/wide_transfer.py, seed 1412, a single shuffled pass over 6,144 unique normalized prompts, 384 updates of 16, AdamW 2e-5. Dolly 15k by Databricks (CC BY-SA 3.0), pinned and filtered, with the existing X65 hash split for four categories. Exclude context tasks and X65 test categories. No exam access. The parent used WikiText, but K-Tok's vocabulary was fitted on mixed v2b including generated material. No clean lineage claim.

For 214 disjoint held-out pairs within categories ordered by response length, prefer the assignment with lower summed per-answer mean negative log likelihood (excluding EOS). Ties fail. Require half to beat base by at least 5 percentage points with a paired 95% bootstrap lower bound above zero (10,000 pair draws, seed 1412), lower reference-answer mean loss, and at most +0.03 nats/token mean regression on the original 20 WikiText windows. Report full, category regressions and all failures. At 50% accuracy marginal SE is 3.4 pp. With 25% discordance, paired 80% power needs roughly 9.6 pp. One seed, coarse screen only. A pass earns fresh generated-answer testing and corrected nine-task evaluation. A miss stops scale-up.

Abort on input mismatch, nonfinite gradients or scores, or 30 minutes. Save transfer.json and sft.pt privately under subhajitlucky/kalia-wide-transfer. Never replace the parent. Reconstruct half from the two endpoints.
