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


def test_failed_checkpoint_write_preserves_previous_file(tmp_path, monkeypatch):
    import train
    import torch

    path = tmp_path / "ckpt.pt"
    path.write_bytes(b"previous checkpoint")
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)

    def interrupted_save(_payload, destination):
        with open(destination, "wb") as handle:
            handle.write(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(train.torch, "save", interrupted_save)
    with pytest.raises(OSError, match="disk full"):
        train.save_checkpoint(path, model, optimizer, 1, 2, {})
    assert path.read_bytes() == b"previous checkpoint"
    assert list(tmp_path.iterdir()) == [path]


def test_scaler_reports_skipped_nonfinite_update():
    import torch
    from train import scaler_step_succeeded

    parameter = torch.nn.Parameter(torch.tensor(1.0))
    optimizer = torch.optim.SGD([parameter], lr=0.1)
    scaler = torch.amp.GradScaler("cpu")
    scaler.scale(parameter * torch.tensor(float("inf"))).backward()
    assert not scaler_step_succeeded(scaler, optimizer)
    assert parameter.item() == 1.0
    optimizer.zero_grad(set_to_none=True)
    scaler.scale(parameter.square()).backward()
    assert scaler_step_succeeded(scaler, optimizer)
    assert parameter.item() < 1.0


def test_checkpoint_round_trips_scaler_state(tmp_path):
    import torch
    from train import save_checkpoint

    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    scaler = torch.amp.GradScaler("cpu")
    scaler.scale(model(torch.ones(1, 2)).sum()).backward()
    scaler.step(optimizer)
    scaler.update()
    path = tmp_path / "ckpt.pt"
    save_checkpoint(path, model, optimizer, 1, 2, {}, scaler)
    restored = torch.load(path, weights_only=False)
    assert restored["scaler"] == scaler.state_dict()


@pytest.mark.parametrize("destination", [None, "example/derived", "example/base"])
def test_hub_resume_preserves_explicit_upload_destination(tmp_path, monkeypatch, destination):
    from types import SimpleNamespace

    args = SimpleNamespace(resume=True, resume_from="example/base",
                           hub_repo=destination, out_dir=tmp_path)

    def download(repo, name, path):
        assert repo == "example/base"
        path.write_bytes(b"source")
        return True

    monkeypatch.setattr(train, "pull_from_hub", download)
    assert train.resolve_resume_checkpoint(args, True, 1).read_bytes() == b"source"
    assert args.hub_repo == destination


@pytest.mark.parametrize(("progress", "name", "end"), [
    (999_999_999, "v2/train.bin", 1_000_000_000),
    (1_800_000_000, "v3/shard_01.bin", 2_000_000_000),
    (2_000_000_000, "v3/shard_02.bin", 3_000_000_000),
    (8_999_999_999, "v3/shard_08.bin", 9_000_000_000),
    (9_000_000_000, "v4/hard_01.bin", 10_000_000_000),
])
def test_n4_resume_ends_at_shard_boundary(progress, name, end):
    from tools.kalia_n4_train_10b_kernel import shard_window
    assert shard_window(progress) == (name, end)


def test_n4_retry_verifies_requested_shard(tmp_path, monkeypatch):
    import hashlib
    from types import SimpleNamespace
    import huggingface_hub as hub
    from tools.kalia_n4_train_10b_kernel import download_data

    names = ["v3/shard_01.bin", "v3/shard_02.bin", "v2/val.bin"]
    entries = []
    for name in names:
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        path.write_bytes(name.encode())
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        entries.append(SimpleNamespace(rfilename=name, lfs=SimpleNamespace(sha256=digest)))
    info = SimpleNamespace(sha="snapshot", siblings=entries)
    monkeypatch.setattr(hub.HfApi, "dataset_info", lambda *a, **kw: info)

    def download(repo, name, *, revision, **kwargs):
        assert revision == info.sha
        return tmp_path / name

    monkeypatch.setattr(hub, "hf_hub_download", download)
    (tmp_path / "train.bin").write_bytes(b"stale legacy cache")
    for name in names[:2]:
        view, _, hashes = download_data("mock", name, tmp_path)
        assert (view / "train.bin").read_bytes() == name.encode()
        assert set(hashes) == {name, names[2]}
    (tmp_path / names[1]).write_bytes(b"wrong shard")
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        download_data("mock", names[1], tmp_path)
