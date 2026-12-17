# 150M scratch geometry pilot

Decision recorded before either arm reported a loss. At step 100 compare mean next-token loss on the same 20 validation windows. Prefer a candidate for a second seed if its mean advantage exceeds 0.02 nats/token and a paired 95% window interval excludes zero. Otherwise use throughput to choose a provisional candidate if it is at least 10% faster. Otherwise keep both open. These are pilot selection criteria. Training seed variance and performance at larger token budgets remain open.

Both shapes use their checked-in candidate configs, identical GPU hardware and identical sampled offsets. Training uses K-Tok 32k and the human-written WikiText-2 raw training split. Validation uses the official validation split. The 40-question school-math development probe reports literal equation matches ignoring whitespace. This tests raw prompted output and treats mathematically equivalent alternative forms as different. The school-math final exam is excluded. The session limit is 90 minutes.

Run [Kaggle pilot](https://www.kaggle.com/code/subhajitlucky/kalia-150m-geometry-pilot). Implementation in `tools/compare_150m_scratch.py`.

Kaggle left the original dual-T4 submission queued. An L4 replacement also remained queued. After confirming the competition restriction on L4, we removed that request and submitted one T4 pilot.

## Result

Both Tesla T4 workers completed 100 updates on identical training windows (3,276,800 tokens per candidate, zero skipped updates). At steps 50 and 100 the wide candidate scored 6.8420 and 6.5537 nats/token. The deep candidate scored 6.9375 and 6.6474. The wide advantage at step 100 was 0.0937 nats/token (paired 95% t interval over 20 windows, 0.0831 to 0.1042). Training throughput was 8,067 versus 7,814 tokens/s and peak PyTorch allocations were 5.01 versus 5.35 GiB. Both had 0/40 exact equation matches.

Select wide for replication on a fresh seed. The interval measures window variation within this run. Generalization across seeds, corpora and larger budgets remains open. The pilot excludes the existing 148M checkpoint. Kaggle lists both final weight files. Raw measurements and generated answers are in [wide.json](wide.json) and [deep.json](deep.json).
