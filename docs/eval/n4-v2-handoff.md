# N4 v2 evaluation handoff

The registered gate compares the existing X64 and N4 checkpoints. The
original direct-eval files on Hugging Face are from the invalid full-FP16
run. Keep them as incident evidence. The gate reads the separate v2 bundle
and rejects results without the matching checkpoint and dataset hashes,
both complete result sets, and a passing numerics probe.

## Kaggle setup

- Attach a code dataset version containing these changes and use
  `kaggle/kernel-metadata-n4-eval.json` with an L4 accelerator. The similarly
  named smoke evaluator uses a different checkpoint and problem set.
- Attach `HF_READ_TOKEN` for the registered model and dataset inputs and
  `HF_WRITE_TOKEN` scoped to the private N4 repository. Set both in Kaggle
  Secrets. The N4 regression kernel uses the same two secrets.
- The N4 training, X64 training, SFT data, SFT training, and chat kernels
  updated with this handoff use the `HF_TOKEN` secret, scoped to the inputs
  and destination for each job. Detach the legacy credential dataset from
  cloud notebooks as you switch each job. Confirm the new secrets work
  before revoking the old token or retiring the private dataset.
- Check the status of the intended kernel version and account quota before
  launch. Wait for an in-flight version to finish.

## Readout

Run `python tools/analyze_n4_gate.py --fetch` after the corrected job has
published its bundle. The command pins one Hub commit, scores the paired
results, and leaves the general regression pending until there is a
checkpoint-bound nine-task result with its own file hash.

The [frozen readout](../preregistrations/2026-12-06-N4-gate-readout.md)
defines the gate and which outcomes justify further GPU time. A passing
N4 stage gate supports a math checkpoint. Promotion of the public base
has its own general-capability threshold.
