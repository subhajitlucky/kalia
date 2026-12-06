# Amendment 1 — N4 eval hardware relaunch

Registered: **2026-12-06T06:49Z**, after the original P100/T4 queue was cleared and
before any eval result was read.

The pre-registered eval (`2026-12-06-N4-gate-readout.md`, SHA-256 `bbb504…`)
was **QUEUED for 101 minutes** (05:05Z–06:46Z) without starting. The user
instructed that the queue be cleared and the eval made to run.

Actions:

- Deleted the queued `subhajitlucky/kalia-n4-eval` version. It had never run;
  no artifacts or partial results existed.
- Re-pushed the **identical kernel code and data sources** as version 1 with an
  explicit **L4** accelerator at 06:47Z. No eval logic, prompt, parser, problem
  set, checkpoint, or gate was changed.
- Status at 06:48:51Z: **RUNNING**, 1,000 problems loaded (600 basic + 400
  hard), base checkpoint step 4,801 loaded.

This is a hardware/queue change only. The primary endpoint remains basic-600,
the gate thresholds and paired readout are unchanged, and no result had been
seen when the relaunch was made.
