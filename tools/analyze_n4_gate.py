#!/usr/bin/env python3
"""Read the N4 math eval and 9-task regression, then apply the frozen gate.

The direct eval writes per-problem rows for the base and N4 arms, in the same
order. This script pairs them, computes the paired accuracy delta, a bootstrap
CI, an exact McNemar test, and the minimum detectable effect. It then reads the
9-task JSON and checks the X64 regression bars.

Usage:
    python3 tools/analyze_n4_gate.py --fetch
    python3 tools/analyze_n4_gate.py --direct-dir /tmp/opencode/n4gate
    python3 tools/analyze_n4_gate.py --direct-dir DIR --bench path/bench_9task.json

No model is loaded. This is a pure readout of eval artifacts.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from tempfile import TemporaryDirectory

HF_RUN = "kalia-lm/kalia-n4-run"
DEFAULT_DIR = "/tmp/opencode/n4gate"
EVAL_PREFIX = "evals/n4-direct-v2"
INFERENCE = "fp32_weights+bf16_autocast"
CHECKPOINTS = {
    "base": "29f67da88e66157c1d6910741876e82a071391e22ec3f123d4a6a39b7091e6d3",
    "n4": "b9f6dff3c3cbce534cfb54f8c3fc04b41aadd08914471d1841934f681a03ecf5",
}
ROW_FILES = ("N4_direct_base_results.json", "N4_direct_n4_results.json")
SET_SIZES = {"basic": 600, "hard": 400}
DATA_REVISION = "cb1cc5fe25c2b1ce97f1cf683c7a9aae01ed1217"
EVAL_DATA = {
    "v2/eval_problems.json": "768030bf2cde1f29242a1f531981c0661d4da143d64e4693372fec63c56adb6c",
    "v4/hard_eval.json": "1e9a515617acbe62ef2ebf0a2765dd88e0719f6173c6f7fcc36e1e7b75fb056e",
}

# X64 final 9-task results, docs/results/x64-full/README.md (2026-11-30).
X64_9TASK = {
    "arc_easy": 0.5035,
    "arc_challenge": 0.2176,
    "boolq": 0.5895,
    "hellaswag": 0.3320,
    "lambada_openai": 0.2865,
    "openbookqa": 0.1800,
    "piqa": 0.6306,
    "sciq": 0.7390,
    "winogrande": 0.5130,
}
X64_MEAN = sum(X64_9TASK.values()) / len(X64_9TASK)

GATE_MEAN = 0.4335          # 1.0 pp below X64
GATE_TASK_DROP = 0.030      # no task more than 3.0 pp below X64
GATE_FORMAT = 0.90
STRONG_DELTA = 0.030        # +3.0 pp


def sha256_file(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def fetch(dest: Path) -> Path:
    from huggingface_hub import HfApi, hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError

    info = HfApi().model_info(HF_RUN)
    if not info.sha:
        raise SystemExit("Could not pin the Hugging Face revision for N4 evidence")
    names = ("manifest.json", *ROW_FILES)
    for name in names:
        try:
            hf_hub_download(HF_RUN, f"{EVAL_PREFIX}/{name}", revision=info.sha, local_dir=dest)
        except EntryNotFoundError as exc:
            raise SystemExit(f"No complete v2 evaluation at {info.sha}: missing {name}") from exc

    regression_files = {"evals/bench_9task.json", "evals/eval_manifest.json"}
    if regression_files <= {file.rfilename for file in (info.siblings or [])}:
        for name in sorted(regression_files):
            hf_hub_download(HF_RUN, name, revision=info.sha, local_dir=dest)
    return dest / EVAL_PREFIX


def load_evaluation(directory: Path) -> tuple[list[dict], list[dict]]:
    path = directory / "manifest.json"
    if not path.is_file():
        raise SystemExit("Missing v2 evaluation manifest. Legacy FP16 outputs cannot be scored.")
    manifest = json.loads(path.read_text())
    if not isinstance(manifest, dict) or manifest.get("schema") != 2:
        raise SystemExit("Unsupported evaluation manifest")
    if manifest.get("checkpoints") != CHECKPOINTS:
        raise SystemExit("Evaluation checkpoint hashes do not match the registered X64 and N4 arms")
    if manifest.get("eval_data") != EVAL_DATA:
        raise SystemExit("Evaluation dataset hashes do not match the registered inputs")
    if manifest.get("inference") != INFERENCE:
        raise SystemExit("Evaluation inference precision does not match the corrected protocol")
    probe = manifest.get("numerics_probe")
    if (not isinstance(probe, dict) or probe.get("n") != 25
            or type(probe.get("hits")) is not int or not 13 <= probe["hits"] <= 25):
        raise SystemExit("Evaluation has no passing 25-item N4 numerics probe")
    hashes = manifest.get("files")
    arms = []
    for name in ROW_FILES:
        rows_path = directory / name
        if not isinstance(hashes, dict) or not rows_path.is_file() or sha256_file(rows_path) != hashes.get(name):
            raise SystemExit(f"Missing or mismatched result file hash: {name}")
        rows = load_rows(rows_path)
        counts = dict.fromkeys(SET_SIZES, 0)
        for row in rows:
            if (not isinstance(row, dict) or not isinstance(row.get("set"), str) or row["set"] not in counts
                    or not isinstance(row.get("q"), str) or type(row.get("gold")) is not int
                    or type(row.get("ok")) is not bool or type(row.get("format_ok")) is not bool):
                raise SystemExit(f"Invalid evaluation row in {name}")
            counts[row["set"]] += 1
        if counts != SET_SIZES:
            raise SystemExit(f"Wrong evaluation set sizes in {name}: {counts}")
        arms.append(rows)
    return arms[0], arms[1]


def load_rows(path: Path) -> list[dict]:
    rows = json.loads(path.read_text())
    if not isinstance(rows, list):
        raise SystemExit(f"{path}: expected a JSON list")
    return rows


def percentile(sorted_values: list[float], q: float) -> float:
    idx = (len(sorted_values) - 1) * q
    lo = int(idx)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = idx - lo
    return sorted_values[lo] * (1.0 - frac) + sorted_values[hi] * frac


def bootstrap_delta(diffs: list[int], n_boot: int, seed: int = 1234) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(diffs)
    boot = []
    for _ in range(n_boot):
        total = 0
        for _ in range(n):
            total += diffs[rng.randrange(n)]
        boot.append(total / n)
    boot.sort()
    return percentile(boot, 0.025), percentile(boot, 0.975)


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value (binomial, p=0.5)."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return min(1.0, 2.0 * tail)


def paired_stats(base_rows: list[dict], n4_rows: list[dict], n_boot: int,
                 label: str) -> dict:
    if len(base_rows) != len(n4_rows):
        raise SystemExit(f"{label}: length mismatch {len(base_rows)} vs {len(n4_rows)}")
    for i, (a, b) in enumerate(zip(base_rows, n4_rows)):
        if (a["set"], a["q"], a["gold"]) != (b["set"], b["q"], b["gold"]):
            raise SystemExit(f"{label}: pair {i} is not aligned")

    n = len(base_rows)
    a = [int(r["ok"]) for r in base_rows]
    b = [int(r["ok"]) for r in n4_rows]
    af = [int(r["format_ok"]) for r in base_rows]
    bf = [int(r["format_ok"]) for r in n4_rows]
    diffs = [y - x for x, y in zip(a, b)]

    acc_a = sum(a) / n
    acc_b = sum(b) / n
    delta = sum(diffs) / n
    b01 = sum(1 for x, y in zip(a, b) if not x and y)
    c10 = sum(1 for x, y in zip(a, b) if x and not y)
    disc = (b01 + c10) / n
    var = max(0.0, (disc - delta * delta) / n)
    se = math.sqrt(var)
    p_mid = (acc_a + acc_b) / 2
    se_unpaired = math.sqrt(2 * p_mid * (1 - p_mid) / n) if 0 < p_mid < 1 else 0.0
    lo, hi = bootstrap_delta(diffs, n_boot)

    return {
        "label": label,
        "n": n,
        "acc_base": acc_a,
        "acc_n4": acc_b,
        "delta": delta,
        "delta_pp": 100 * delta,
        "ci95": [lo, hi],
        "ci95_pp": [100 * lo, 100 * hi],
        "p_mcnemar": mcnemar_exact(b01, c10),
        "b_base_wrong_n4_right": b01,
        "c_base_right_n4_wrong": c10,
        "discordance": disc,
        "se_paired": se,
        "se_unpaired": se_unpaired,
        "mde80_pp": 100 * 2.802 * se,
        "format_base": sum(af) / n,
        "format_n4": sum(bf) / n,
        "format_delta_pp": 100 * (sum(bf) - sum(af)) / n,
    }


def subset(rows: list[dict], set_name: str | None) -> list[dict]:
    if set_name is None:
        return rows
    return [r for r in rows if r.get("set") == set_name]


def fmt_pct(x: float) -> str:
    return f"{100 * x:.2f}%"


def signed_pp(x: float) -> str:
    return f"{100 * x:+.2f}"


def math_band(stats: dict) -> str:
    if stats["delta"] <= 0:
        return "fail"
    if stats["delta"] >= STRONG_DELTA and stats["ci95"][0] > 0:
        return "strong"
    return "weak"


def bench_stats(path: Path) -> dict | None:
    if not path.exists():
        return None
    manifest_path = path.with_name("eval_manifest.json")
    if not manifest_path.is_file():
        raise SystemExit("9-task results require a checkpoint-bound eval_manifest.json")
    provenance = json.loads(manifest_path.read_text())
    if (provenance.get("checkpoint", {}).get("sha256") != CHECKPOINTS["n4"]
            or provenance.get("bench_sha256") != sha256_file(path)
            or set(provenance.get("tasks", [])) != set(X64_9TASK) or provenance.get("limit") != 2000):
        raise SystemExit("9-task provenance does not match the registered N4 checkpoint and protocol")
    raw = json.loads(path.read_text())
    # Accept either the flat lm-eval map or a {"results": {...}} wrapper.
    results = raw.get("results", raw)
    out = {}
    for task in X64_9TASK:
        rec = results.get(task)
        if not isinstance(rec, dict):
            raise SystemExit(f"Missing task in N4 regression: {task}")
        acc = rec.get("acc,none", rec.get("acc"))
        if type(acc) not in (float, int) or not 0 <= acc <= 1:
            raise SystemExit(f"Invalid accuracy in N4 regression: {task}")
        out[task] = float(acc)
    mean = sum(out.values()) / len(out)
    deltas = {t: out[t] - X64_9TASK[t] for t in out}
    return {
        "acc": out,
        "mean": mean,
        "mean_pass": mean >= GATE_MEAN,
        "deltas_pp": {t: 100 * d for t, d in deltas.items()},
        "task_pass": all(d >= -GATE_TASK_DROP for d in deltas.values()),
        "worst_task": min(deltas, key=deltas.get),
        "worst_drop_pp": 100 * min(deltas.values()),
    }


def render(stats: dict, bench: dict | None, band: str, gate: dict) -> str:
    lines = []
    lines.append("# N4 gate readout\n")
    lines.append("## Math, primary (600 basic)\n")
    lines.append("| arm | accuracy | format |")
    lines.append("|---|---:|---:|")
    lines.append(f"| X64 base | {fmt_pct(stats['acc_base'])} | {fmt_pct(stats['format_base'])} |")
    lines.append(f"| N4 | {fmt_pct(stats['acc_n4'])} | {fmt_pct(stats['format_n4'])} |")
    lines.append("")
    lines.append("| paired statistic | value |")
    lines.append("|---|---:|")
    lines.append(f"| delta (N4 - base) | **{signed_pp(stats['delta'])} pp** |")
    lines.append(f"| 95% bootstrap CI | [{signed_pp(stats['ci95'][0])}, {signed_pp(stats['ci95'][1])}] pp |")
    lines.append(f"| McNemar exact p | {stats['p_mcnemar']:.4f} |")
    lines.append(f"| discordant pairs (base wrong, N4 right / reverse) | {stats['b_base_wrong_n4_right']} / {stats['c_base_right_n4_wrong']} |")
    lines.append(f"| paired SE | {100 * stats['se_paired']:.2f} pp |")
    lines.append(f"| unpaired SE (reference) | {100 * stats['se_unpaired']:.2f} pp |")
    lines.append(f"| MDE at 80% power | {stats['mde80_pp']:.2f} pp |")
    lines.append("")
    lines.append(f"**Math band:** `{band}` (strong = delta >= +3.0 pp and CI lower > 0).")
    lines.append("")

    lines.append("## 9-task regression\n")
    if bench is None:
        lines.append("**Pending.** No attested nine-task regression is available.\n")
    else:
        lines.append("| task | X64 | N4 | delta |")
        lines.append("|---|---:|---:|---:|")
        for task in X64_9TASK:
            lines.append(
                f"| {task} | {fmt_pct(X64_9TASK[task])} | {fmt_pct(bench['acc'][task])} | "
                f"{signed_pp(bench['acc'][task] - X64_9TASK[task])} pp |")
        lines.append(f"| **mean** | **{fmt_pct(X64_MEAN)}** | **{fmt_pct(bench['mean'])}** | "
                     f"**{signed_pp(bench['mean'] - X64_MEAN)} pp** |")
        lines.append("")
        lines.append(f"- mean gate (>= {fmt_pct(GATE_MEAN)}): **{'PASS' if bench['mean_pass'] else 'FAIL'}**")
        lines.append(f"- per-task guard (no task > 3.0 pp below X64): **{'PASS' if bench['task_pass'] else 'FAIL'}**")
        lines.append(f"- worst task: `{bench['worst_task']}` at {bench['worst_drop_pp']:+.2f} pp vs X64\n")

    lines.append("## Gate\n")
    lines.append(f"- math > base: **{'PASS' if gate['math_pass'] else 'FAIL'}** "
                 f"({signed_pp(stats['delta'])} pp)")
    lines.append(f"- basic format >= 90%: **{'PASS' if gate['format_pass'] else 'FAIL'}** "
                 f"({fmt_pct(stats['format_n4'])})")
    if bench is None:
        lines.append("- 9-task mean: **PENDING**")
        lines.append("- per-task guard: **PENDING**")
    else:
        lines.append(f"- 9-task mean >= 43.35%: **{'PASS' if bench['mean_pass'] else 'FAIL'}**")
        lines.append(f"- per-task guard: **{'PASS' if bench['task_pass'] else 'FAIL'}**")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--fetch", action="store_true", help="download eval artifacts from HF first")
    ap.add_argument("--direct-dir", default=DEFAULT_DIR)
    ap.add_argument("--bench", default=None)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    dest = Path(args.direct_dir)
    with TemporaryDirectory(prefix="kalia-n4-eval-") as staging:
        evaluation_dir = fetch(Path(staging)) if args.fetch else dest
        base_rows, n4_rows = load_evaluation(evaluation_dir)
        default_bench = Path(staging) / "evals/bench_9task.json" if args.fetch else dest / "bench_9task.json"
        bench_path = Path(args.bench) if args.bench else default_bench
        if args.bench and not bench_path.is_file():
            raise SystemExit(f"Requested 9-task results file is missing: {bench_path}")
        bench = bench_stats(bench_path)

    overall = paired_stats(base_rows, n4_rows, args.n_boot, "all")
    basic = paired_stats(subset(base_rows, "basic"), subset(n4_rows, "basic"),
                         args.n_boot, "basic")
    hard_base, hard_n4 = subset(base_rows, "hard"), subset(n4_rows, "hard")
    hard = paired_stats(hard_base, hard_n4, args.n_boot, "hard") if hard_base else None

    gate = {
        "math_pass": basic["delta"] > 0,
        "format_pass": basic["format_n4"] >= GATE_FORMAT,
        "mean_pass": bool(bench and bench["mean_pass"]),
        "task_pass": bool(bench and bench["task_pass"]),
    }
    gate["all_pass"] = all(gate.values()) if bench else None
    band = math_band(basic)

    report = {
        "experiment": "N4-gate-readout",
        "overall": overall,
        "basic": basic,
        "hard_exploratory": hard,
        "nine_task": bench,
        "x64_mean": X64_MEAN,
        "math_band": band,
        "gate": gate,
    }

    md = render(basic, bench, band, gate)
    out = Path(args.out) if args.out else dest / "N4_gate_report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md + "\n")
    (out.with_suffix(".json")).write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(md)
    print(f"\nwrote {out} and {out.with_suffix('.json')}")


if __name__ == "__main__":
    main()
