from pathlib import Path

import pytest

import train


def test_explicit_resume_requires_an_existing_checkpoint(tmp_path):
    root = Path(__file__).resolve().parent
    with pytest.raises(FileNotFoundError, match="resume checkpoint"):
        train.main([
            "--config", str(root / "configs/kalia-v150-smoke.yaml"),
            "--data-dir", str(tmp_path / "unused-data"),
            "--out-dir", str(tmp_path),
            "--resume",
        ])


def test_failed_hub_resume_cannot_use_stale_local_file(tmp_path, monkeypatch):
    root = Path(__file__).resolve().parent
    (tmp_path / "ckpt.pt").write_bytes(b"old partial local checkpoint")
    monkeypatch.setattr(train, "pull_from_hub", lambda *args: False)
    with pytest.raises(RuntimeError, match="Hub checkpoint"):
        train.main([
            "--config", str(root / "configs/kalia-v150-smoke.yaml"),
            "--data-dir", str(tmp_path / "unused-data"),
            "--out-dir", str(tmp_path),
            "--resume", "--hub-repo", "example/run",
        ])


@pytest.mark.parametrize("kernel", ["kalia_n4_train_kernel", "kalia_n4_train_10b_kernel"])
@pytest.mark.parametrize("failure", ["remote_missing", "local_cache"])
def test_n4_resume_does_not_fall_back_to_x64(kernel, failure, monkeypatch):
    import importlib

    import huggingface_hub
    from huggingface_hub.errors import EntryNotFoundError, LocalEntryNotFoundError

    job = importlib.import_module(f"tools.{kernel}")
    requests = []

    def download(repo, *args, **kwargs):
        requests.append(repo)
        if failure == "local_cache":
            raise LocalEntryNotFoundError("no local copy after connection failure")
        raise EntryNotFoundError("remote checkpoint missing")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    if failure == "local_cache":
        monkeypatch.setenv("KALIA_INIT_N4", "1")
        error = LocalEntryNotFoundError
    else:
        monkeypatch.delenv("KALIA_INIT_N4", raising=False)
        error = RuntimeError

    with pytest.raises(error):
        job.local_ckpt("test credential")
    assert requests == [job.HF_RUN]
