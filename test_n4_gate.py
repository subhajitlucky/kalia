import hashlib
import json
import sys

import pytest

from tools import analyze_n4_gate


@pytest.fixture
def evaluation(tmp_path):
    files = {}
    for arm in ("base", "n4"):
        rows = [
            {
                "set": category,
                "q": f"{category} question {i}",
                "gold": i,
                "ok": arm == "n4",
                "format_ok": True,
            }
            for category, count in (("basic", 600), ("hard", 400))
            for i in range(count)
        ]
        name = f"N4_direct_{arm}_results.json"
        path = tmp_path / name
        path.write_text(json.dumps(rows))
        files[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {
        "schema": 2,
        "inference": "fp32_weights+bf16_autocast",
        "numerics_probe": {"n": 25, "hits": 13},
        "checkpoints": {
            "base": "29f67da88e66157c1d6910741876e82a071391e22ec3f123d4a6a39b7091e6d3",
            "n4": "b9f6dff3c3cbce534cfb54f8c3fc04b41aadd08914471d1841934f681a03ecf5",
        },
        "eval_data": {
            "v2/eval_problems.json": "768030bf2cde1f29242a1f531981c0661d4da143d64e4693372fec63c56adb6c",
            "v4/hard_eval.json": "1e9a515617acbe62ef2ebf0a2765dd88e0719f6173c6f7fcc36e1e7b75fb056e",
        },
        "files": files,
    }
    return tmp_path, manifest


def run_analyzer(directory, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["analyze_n4_gate", "--direct-dir", str(directory), "--n-boot", "10"])
    analyze_n4_gate.main()


def test_legacy_results_do_not_produce_a_gate_verdict(evaluation, monkeypatch):
    directory, _ = evaluation
    with pytest.raises(SystemExit, match="manifest"):
        run_analyzer(directory, monkeypatch)
    assert not (directory / "N4_gate_report.json").exists()


@pytest.mark.parametrize("fault", ["wrong_checkpoint", "numerics", "modified_rows"])
def test_rejects_unattested_evidence(evaluation, fault, monkeypatch):
    directory, manifest = evaluation
    if fault == "wrong_checkpoint":
        manifest["checkpoints"]["n4"] = "0" * 64
    elif fault == "numerics":
        manifest["numerics_probe"]["hits"] = 0
    else:
        (directory / "N4_direct_base_results.json").write_text("[]")
    (directory / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(SystemExit, match="checkpoint|probe|hash"):
        run_analyzer(directory, monkeypatch)
    assert not (directory / "N4_gate_report.json").exists()


def test_paired_evidence_can_be_read_without_a_regression_result(evaluation, monkeypatch):
    directory, manifest = evaluation
    (directory / "manifest.json").write_text(json.dumps(manifest))
    run_analyzer(directory, monkeypatch)
    report = json.loads((directory / "N4_gate_report.json").read_text())
    assert report["math_band"] == "strong"
    assert report["basic"]["n"] == 600
    assert report["gate"]["all_pass"] is None
