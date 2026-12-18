# Corrected nine-task benchmark · 18 December 2026

**Completed on private Kaggle GPU (`subhajitlucky/kalia-corrected-9task-eval` v1, 4,160.1 s). Resolves the D125 benchmark-boundary uncertainty for v0.3.1, X64 and Advanced-v1.** [Full report](report.json) · [v0.3.1](bench_v031.json) · [X64](bench_x64.json) · [Advanced-v1](bench_advanced.json)

- Checkpoints verified by SHA-256: v0.3.1 `best_merged.pt` `f59e059c…`, X64 `ckpt.pt` `29f67da8…`, Advanced-v1 `advanced_resume.pt` `64d2efe5…`.
- Same session, same cached datasets for all three models; `lm-eval 0.4.9`, `transformers 4.57.6`, `datasets 4.8.5`, `torch 2.11.0+cu130`, limit 2,000 per task, 0-shot.
- `eval_bench.py` / `kalia_lm.py` use corrected **`joint-context-continuation-v2`** tokenization and `windowed-all-targets-v1` scoring. Results match the historical aggregate values, resolving the D125 provisional caveat for these checkpoints. Caveat: upstream lm-eval dataset revisions are not explicitly pinned; this run is internally paired because all models used the same downloaded cache.

| Task | v0.3.1 · 58M | X64 · 148M | Advanced-v1 |
|---|---:|---:|---:|
| ARC-Easy | 0.4800 | 0.5035 | **0.5330** |
| ARC-Challenge | 0.2014 | 0.2176 | **0.2201** |
| BoolQ | 0.5435 | **0.5895** | 0.4790 |
| HellaSwag | 0.3235 | 0.3320 | **0.3355** |
| LAMBADA | 0.2700 | **0.2865** | 0.2450 |
| OpenBookQA | 0.1640 | **0.1800** | 0.1700 |
| PIQA | 0.6197 | **0.6306** | 0.6202 |
| SciQ | 0.7080 | 0.7390 | **0.7520** |
| WinoGrande | 0.5225 | 0.5130 | **0.5241** |
| **Mean** | **0.4258** | **0.4435** | **0.4310** |

- X64 vs v0.3.1: **+1.77 pp** (1.77 pp mean gain; still below the 46.8% release threshold).
- Advanced-v1 vs X64: **−1.25 pp** (mean regression; BoolQ −11.05 pp and LAMBADA −4.15 pp offset gains in ARC-Easy +2.95, SciQ +1.30 and WinoGrande +1.10).
- **Decision:** v0.3.1 remains the public base; X64 remains the best private research checkpoint; Advanced-v1 is not promoted. Close the 150M free-tier training line and record the result.
