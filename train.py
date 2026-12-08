"""Train KALIA: single-process or DDP (torchrun), resumable, time-budgeted."""

import argparse
import csv
import datetime
import math
import os
import shutil
import tempfile
import time
from pathlib import Path

import torch
import yaml
from torch.optim import AdamW

import json

from data import MixtureDataset, TokenDataset
from crb_pairs import CounterfactualPairDataset
from intervention_pairs import InterventionDataset
from mixture import SourceMixtureDataset, per_source_loss, strategy_counts
from model import GPT, GPTConfig
from optim import MuonWithAuxAdam, split_muon_params
from patha import PathaReplayDataset


def parse_args(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, default=Path("out"))
    p.add_argument("--resume", action="store_true", help="resume from out_dir/ckpt.pt or --hub-repo")
    p.add_argument("--resume-from", type=str, default=None,
                   help="resume from a local ckpt.pt file, a directory containing one, "
                        "or an HF repo id (implies --resume; repo pull needs HF_TOKEN)")
    p.add_argument("--hub-repo", type=str, default=None, help="HF repo id for checkpoint sync")
    p.add_argument("--max-steps", type=int, default=None, help="override config max_steps")
    p.add_argument("--max-minutes", type=float, default=None, help="stop after this many minutes")
    p.add_argument("--target-val-loss", type=float, default=None, help="decay and stop once reached")
    p.add_argument("--decay-steps-after-target", type=int, default=None)
    p.add_argument("--cf-pairs", type=Path, default=None,
                   help="X38 counterfactual pair JSONL; enables the CRB auxiliary loss")
    p.add_argument("--crb-weight", type=float, default=None,
                   help="override train.crb_weight for one-off runs")
    p.add_argument("--ip-pairs", type=Path, default=None,
                   help="X40 intervention-pair JSONL; adds the pair batch and the IP loss")
    p.add_argument("--ip-lm-weight", type=float, default=None,
                   help="override train.ip_lm_weight (pair LM term)")
    p.add_argument("--ip-state-weight", type=float, default=None,
                   help="override train.ip_state_weight (counterfactual next-state term)")
    p.add_argument("--ip-div-weight", type=float, default=None,
                   help="override train.ip_div_weight (slot-diversity term)")
    p.add_argument("--ip-batch-size", type=int, default=None,
                   help="override train.ip_batch_size")
    p.add_argument("--seed", type=int, default=None)
    p.add_argument(
        "--doc-mask",
        action="store_true",
        help="block attention and loss across document boundaries (EOS-delimited)",
    )
    p.add_argument(
        "--replay-bin",
        type=Path,
        default=None,
        help="frozen replay shard for continual learning (CL-1); requires replay_prob > 0",
    )
    # Kautilya arm (v0.3.0 Step 4): per-source bins sampled at runtime weights,
    # instead of the offline pre-blend produced by mix_bins.py.
    p.add_argument(
        "--sources",
        nargs="*",
        default=None,
        help="source names, e.g. fineweb tinystories cosmopedia python",
    )
    p.add_argument(
        "--source-bins",
        nargs="*",
        type=Path,
        default=None,
        help="one .bin per source, in the same order as --sources",
    )
    p.add_argument(
        "--source-weights",
        default=None,
        help='JSON object of source weights, e.g. {"fineweb":0.6,"python":0.05}',
    )
    return p.parse_args(argv)


def load_config(path: Path) -> dict:
    with open(path) as fh:
        return yaml.safe_load(fh)


def setup_distributed():
    if "RANK" in os.environ:
        # Rank zero may upload multi-GB checkpoints while peers wait.
        torch.distributed.init_process_group(backend="nccl", timeout=datetime.timedelta(hours=2))
        rank = int(os.environ["RANK"])
        world = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ.get("LOCAL_RANK", 0))
        torch.cuda.set_device(local_rank)
        return rank, world
    return 0, 1


def rank_zero_call(is_master: bool, world: int, action):
    """Run an action on rank zero and propagate its result or failure to peers."""
    result = [None, None]
    if is_master:
        try:
            result[0] = action()
        except Exception as exc:
            result[1] = f"{type(exc).__name__}: {exc}"
    if world > 1:
        torch.distributed.broadcast_object_list(result, src=0)
    if result[1] is not None:
        raise RuntimeError(f"Rank-zero operation failed: {result[1]}")
    return result[0]


def rank_zero_flag(value: bool, is_master: bool, world: int, device) -> bool:
    if world == 1:
        return value
    flag = torch.tensor([int(value) if is_master else 0], device=device)
    torch.distributed.broadcast(flag, src=0)
    return bool(flag.item())


SCHEDULES = ("cosine", "wsd")
DECAY_SHAPES = ("linear", "cosine", "inv_sqrt")


def decay_factor(progress: float, shape: str = "linear") -> float:
    """Decay multiplier: 1.0 where the decay starts, 0.0 where it ends."""
    t = min(1.0, max(0.0, progress))
    if shape == "linear":
        return 1.0 - t
    if shape == "cosine":
        return 0.5 * (1.0 + math.cos(math.pi * t))
    if shape == "inv_sqrt":
        return 1.0 - math.sqrt(t)
    raise ValueError(f"unknown decay shape {shape!r}; expected one of {DECAY_SHAPES}")


def wsd_decay_steps(train_cfg: dict) -> int:
    return max(1, int(round(float(train_cfg.get("wsd_decay_frac", 0.1)) * train_cfg["max_steps"])))


def wsd_lr_scale(step: int, train_cfg: dict) -> float:
    """Warmup-stable-decay: hold the peak, then anneal once, at the very end.

    A cosine spends the whole run decaying, so every step it does not reach is
    schedule already spent. v0.2.0's last 31% of steps were flat and cost 6.3
    GPU-hours for no measurable val movement. WSD holds the peak and pays for
    the anneal once, in a window that can be moved to wherever the run actually
    ends -- `wsd_decay_frac` for the scheduled case, or the target-loss path's
    `decay_start`, which composes with this unchanged. That movable anneal is
    the "flexible decay timing" the 2026-09-23 backlog (E11, Kimi K2 / GLM-4.5
    / IMU-1) asked for and never got.

    The decay *shape* is a knob here, not a finding. `linear` is the default
    because none of the three has been measured at 58M on this project; the
    convex decay the WSD literature favours is available as `inv_sqrt`, and
    should be selected by measurement rather than by inheritance.
    """
    max_steps = train_cfg["max_steps"]
    warmup = train_cfg["warmup_steps"]
    decay_start = max(warmup, max_steps - wsd_decay_steps(train_cfg))
    if step < decay_start:
        return 1.0
    span = max(1, max_steps - decay_start)
    progress = min(1.0, (step - decay_start) / span)
    floor = train_cfg["min_lr_ratio"]
    return floor + (1.0 - floor) * decay_factor(progress, train_cfg.get("decay_shape", "linear"))


def base_lr_scale(step: int, train_cfg: dict) -> float:
    """Schedule multiplier in [min_lr_ratio, 1] (warmup, then cosine or WSD)."""
    if step < train_cfg["warmup_steps"]:
        return (step + 1) / train_cfg["warmup_steps"]
    if train_cfg.get("lr_schedule", "cosine") == "wsd":
        return wsd_lr_scale(step, train_cfg)
    if step >= train_cfg["max_steps"]:
        return train_cfg["min_lr_ratio"]
    progress = (step - train_cfg["warmup_steps"]) / max(
        1, train_cfg["max_steps"] - train_cfg["warmup_steps"]
    )
    coeff = 0.5 * (1.0 + math.cos(math.pi * progress))
    return train_cfg["min_lr_ratio"] + coeff * (1 - train_cfg["min_lr_ratio"])


def lr_scale(step: int, train_cfg: dict, decay_start: int | None = None) -> float:
    """Schedule multiplier; after a target loss is reached, decay and stop."""
    if decay_start is None or step < decay_start:
        return base_lr_scale(step, train_cfg)
    decay_steps = max(1, int(train_cfg.get("decay_steps_after_target", 1)))
    progress = min(1.0, (step - decay_start) / decay_steps)
    start = base_lr_scale(decay_start, train_cfg)
    floor = train_cfg["min_lr_ratio"]
    return floor + (start - floor) * decay_factor(progress, train_cfg.get("decay_shape", "linear"))


def validate_schedule(train_cfg: dict) -> None:
    """Refuse a schedule the run cannot honour, before any GPU work is spent."""
    schedule = train_cfg.get("lr_schedule", "cosine")
    if schedule not in SCHEDULES:
        raise SystemExit(f"lr_schedule must be one of {SCHEDULES}, not {schedule!r}")
    shape = train_cfg.get("decay_shape", "linear")
    if shape not in DECAY_SHAPES:
        raise SystemExit(f"decay_shape must be one of {DECAY_SHAPES}, not {shape!r}")
    if schedule == "wsd":
        frac = float(train_cfg.get("wsd_decay_frac", 0.1))
        if not 0.0 < frac <= 1.0:
            raise SystemExit(f"wsd_decay_frac must be in (0, 1], not {frac}")
        if train_cfg["warmup_steps"] >= train_cfg["max_steps"]:
            raise SystemExit(
                f"wsd needs a stable phase, but warmup_steps {train_cfg['warmup_steps']} "
                f">= max_steps {train_cfg['max_steps']}"
            )


def build_optimizer(model, train_cfg: dict):
    """AdamW for everything, or Muon on hidden 2D weights + AdamW for the rest.

    Every param group carries a ``base_lr`` so the training loop can apply one
    shared schedule multiplier.
    """
    if train_cfg.get("optimizer", "adamw") == "adamw":
        optimizer = AdamW(
            model.parameters(),
            lr=train_cfg["learning_rate"],
            betas=(train_cfg["beta1"], train_cfg["beta2"]),
            weight_decay=train_cfg["weight_decay"],
        )
        for group in optimizer.param_groups:
            group["base_lr"] = train_cfg["learning_rate"]
        return optimizer

    hidden, other = split_muon_params(model)
    return MuonWithAuxAdam(
        hidden,
        other,
        muon_lr=train_cfg["muon_learning_rate"],
        muon_momentum=train_cfg.get("muon_momentum", 0.95),
        muon_weight_decay=train_cfg.get("muon_weight_decay", 0.0),
        ns_steps=train_cfg.get("ns_steps", 5),
        muon_plus=train_cfg.get("muon_plus", "none"),
        adam_lr=train_cfg["learning_rate"],
        adam_betas=(train_cfg["beta1"], train_cfg["beta2"]),
        adam_weight_decay=train_cfg["weight_decay"],
    )


def save_checkpoint(path: Path, model, optimizer, step: int, tokens: int, config: dict, scaler=None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = model.module if hasattr(model, "module") else model
    payload = {
        "model": raw.state_dict(),
        "optimizer": optimizer.state_dict(),
        "step": step,
        "tokens": tokens,
        "config": config,
    }
    if scaler is not None:
        payload["scaler"] = scaler.state_dict()
    fd, temp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    try:
        torch.save(payload, temp_name)
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)


def scaler_step_succeeded(scaler, optimizer) -> bool:
    previous_scale = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    return scaler.get_scale() >= previous_scale


def push_to_hub(local_path: Path, repo_id: str, path_in_repo: str) -> None:
    from huggingface_hub import HfApi

    api = HfApi(token=os.environ.get("HF_TOKEN"))
    api.create_repo(repo_id, repo_type="model", private=True, exist_ok=True)
    api.upload_file(path_or_fileobj=str(local_path), path_in_repo=path_in_repo, repo_id=repo_id)


def pull_from_hub(repo_id: str, path_in_repo: str, local_path: Path) -> bool:
    from huggingface_hub import hf_hub_download

    try:
        downloaded = hf_hub_download(
            repo_id=repo_id, filename=path_in_repo, token=os.environ.get("HF_TOKEN")
        )
    except Exception as exc:  # noqa: BLE001 - any failure means "not available"
        print(f"resume: could not pull {path_in_repo} ({exc})")
        return False
    local_path.parent.mkdir(parents=True, exist_ok=True)
    # Write to a temp file and atomically swap it in, so concurrent readers
    # can never observe a partially written checkpoint.
    tmp_path = local_path.with_suffix(local_path.suffix + ".tmp")
    shutil.copyfile(downloaded, tmp_path)
    os.replace(tmp_path, local_path)
    return True


def resolve_resume_checkpoint(args, is_master: bool, world: int) -> Path | None:
    if not (args.resume or args.resume_from):
        return None

    checkpoint = args.out_dir / "ckpt.pt"
    source = Path(args.resume_from) if args.resume_from else None
    if source is not None and (source.exists() or source.is_absolute() or source.suffix == ".pt"):
        checkpoint = source / "ckpt.pt" if source.is_dir() else source
        repo = None
    else:
        repo = args.resume_from or args.hub_repo

    if repo or args.hub_repo:
        args.hub_repo = args.hub_repo or repo
        error = [None]
        if is_master:
            try:
                if repo and not pull_from_hub(repo, "checkpoints/ckpt.pt", checkpoint):
                    raise RuntimeError(f"Hub checkpoint unavailable in {repo}")
                if not repo or args.hub_repo == repo:
                    for name in ("train_log.csv", "val_log.csv"):
                        pull_from_hub(args.hub_repo, f"logs/{name}", args.out_dir / name)
            except Exception as exc:
                error[0] = f"Could not restore Hub checkpoint or logs from {repo or args.hub_repo}: {exc}"
        if world > 1:
            torch.distributed.broadcast_object_list(error, src=0)
        if error[0]:
            raise RuntimeError(error[0])

    if not checkpoint.is_file():
        raise FileNotFoundError(f"resume checkpoint not found: {checkpoint}")
    return checkpoint


@torch.no_grad()
def evaluate(
    model,
    dataset,
    eval_steps: int,
    bytes_per_token: float | None = None,
    doc_mask: bool = False,
):
    """Held-out loss. With ``doc_mask``, attention is masked exactly as training masks it.

    X17 measured intra-document masking at +0.0444 nats *worse*, and the number
    was an artifact: the control trained and was tested matched, while the
    treatment trained masked and was tested with full causal attention. The
    registration had named this -- *"the eval must use the same masking as
    training to be meaningful"* -- in its pass branch, and nothing implemented it.

    **What is and is not matched.** Only ``attn_mask`` is applied. ``loss_mask``
    is deliberately *not*: a document mask also drops boundary positions from the
    loss, so applying it would average the treatment over a different set of
    tokens than the control and make the two columns incomparable -- the problem
    this fixes, not a second instance of it. Attention is what the mechanism
    changes; the loss set is held constant.

    With ``doc_mask`` false this is byte-identical to what every recorded run
    used, which is asserted by a test rather than assumed.
    """
    model = model.module if hasattr(model, "module") else model
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device
    total = 0.0
    for _ in range(eval_steps):
        if doc_mask:
            x, y, attn_mask, _ = dataset.get_batch(8, device, return_masks=True)
            _, loss = model(x, y, attn_mask=attn_mask)
        else:
            x, y = dataset.get_batch(8, device)
            _, loss = model(x, y)
        total += loss.item()
    if was_training:
        model.train()
    mean_loss = total / eval_steps
    bpb = mean_loss / math.log(2) / bytes_per_token if bytes_per_token else None
    return mean_loss, bpb


def compute_bytes_per_token(dataset, encoder, n_batches: int = 20) -> float:
    """Average UTF-8 bytes per token on this dataset (for bits-per-byte)."""
    total_bytes = 0
    total_tokens = 0
    for _ in range(n_batches):
        x, _ = dataset.get_batch(8, torch.device("cpu"))
        for row in x:
            total_bytes += len(encoder.decode(row.tolist()).encode("utf-8"))
            total_tokens += int(row.numel())
    return total_bytes / total_tokens


def update_ema(ema_state: dict, model_state: dict, beta: float) -> None:
    """EMA of model weights (for a smoother final checkpoint)."""
    for key, value in model_state.items():
        ema_state[key].mul_(beta).add_(value.detach().float(), alpha=1 - beta)


@torch.no_grad()
def print_sample(model, sample_tokens: int) -> None:
    raw = model.module if hasattr(model, "module") else model
    device = next(raw.parameters()).device
    prompt = torch.tensor([[464]], device=device)  # "Once" via GPT-2 BPE
    out = raw.generate(prompt, max_new_tokens=sample_tokens, temperature=0.8, top_k=200)
    print("sample ids:", out[0].tolist()[:20], "...")


def main(argv=None) -> None:
    args = parse_args(argv)
    config = load_config(args.config)
    train_cfg = dict(config["train"])
    if args.max_steps is not None:
        train_cfg["max_steps"] = args.max_steps
    if args.seed is not None:
        train_cfg["seed"] = args.seed
    if args.target_val_loss is not None:
        train_cfg["target_val_loss"] = args.target_val_loss
    # Config-driven so a micro-ablation arm can enable it without ablate.py
    # needing to know about the flag; --doc-mask forces it on for one-off runs.
    doc_mask = bool(args.doc_mask or train_cfg.get("doc_mask", False))
    if args.decay_steps_after_target is not None:
        train_cfg["decay_steps_after_target"] = args.decay_steps_after_target
    crb_weight = (
        args.crb_weight
        if args.crb_weight is not None
        else float(train_cfg.get("crb_weight", 0.0))
    )
    crb_margin = float(train_cfg.get("crb_margin", 0.5))
    crb_batch_size = int(train_cfg.get("crb_batch_size", 8))
    crb_every = int(train_cfg.get("crb_every", 1))
    if crb_weight > 0 and args.cf_pairs is None:
        raise ValueError("crb_weight > 0 requires --cf-pairs")
    cf_ds = (
        CounterfactualPairDataset(
            args.cf_pairs,
            max_len=int(train_cfg.get("crb_max_len", 128)),
        )
        if args.cf_pairs is not None
        else None
    )
    ip_lm_weight = (
        args.ip_lm_weight
        if args.ip_lm_weight is not None
        else float(train_cfg.get("ip_lm_weight", 1.0))
    )
    ip_state_weight = (
        args.ip_state_weight
        if args.ip_state_weight is not None
        else float(train_cfg.get("ip_state_weight", 0.0))
    )
    ip_div_weight = (
        args.ip_div_weight
        if args.ip_div_weight is not None
        else float(train_cfg.get("ip_div_weight", 0.0))
    )
    ip_batch_size = (
        args.ip_batch_size
        if args.ip_batch_size is not None
        else int(train_cfg.get("ip_batch_size", 8))
    )
    ip_every = int(train_cfg.get("ip_every", 1))
    if (ip_state_weight > 0 or ip_div_weight > 0) and args.ip_pairs is None:
        raise ValueError("ip_state_weight/ip_div_weight > 0 requires --ip-pairs")
    if args.ip_pairs is not None and ip_lm_weight <= 0 and ip_state_weight <= 0 and ip_div_weight <= 0:
        raise ValueError("--ip-pairs is set but every IP weight is zero")
    validate_schedule(train_cfg)

    rank, world = setup_distributed()
    is_master = rank == 0
    try:
        resume_path = resolve_resume_checkpoint(args, is_master, world)
    except Exception:
        if world > 1:
            torch.distributed.destroy_process_group()
        raise
    device = (
        torch.device("cuda", torch.cuda.current_device())
        if torch.cuda.is_available()
        else torch.device("cpu")
    )
    is_cuda = device.type == "cuda"

    torch.manual_seed(train_cfg["seed"] + rank)
    device_type = "cuda" if torch.cuda.is_available() else "cpu"

    model_cfg = GPTConfig(**config["model"])
    if cf_ds is not None and cf_ds.max_len > model_cfg.context_len:
        raise ValueError(
            f"crb_max_len {cf_ds.max_len} exceeds model context {model_cfg.context_len}"
        )
    ip_ds = None
    if args.ip_pairs is not None:
        ip_prefix_len = int(train_cfg.get("ip_prefix_len", 64))
        ip_suffix_len = int(train_cfg.get("ip_suffix_len", 64))
        if ip_prefix_len + ip_suffix_len > model_cfg.context_len:
            raise ValueError(
                f"ip_prefix_len + ip_suffix_len ({ip_prefix_len + ip_suffix_len}) "
                f"exceeds model context {model_cfg.context_len}"
            )
        if model_cfg.event_slots > 0 and ip_prefix_len != model_cfg.event_chunk:
            raise ValueError(
                "the X40 workspace writes at event_chunk; the prompt must end at "
                f"that boundary (prefix {ip_prefix_len}, chunk {model_cfg.event_chunk})"
            )
        if (ip_state_weight > 0 or ip_div_weight > 0) and not (
            model_cfg.event_slots > 0 and model_cfg.event_head
        ):
            raise ValueError(
                "the auxiliary state/diversity loss requires event_slots > 0 "
                "and event_head = true"
            )
        ip_ds = InterventionDataset(
            args.ip_pairs, prefix_len=ip_prefix_len, suffix_len=ip_suffix_len
        )
    model = GPT(model_cfg).to(device)
    if is_master:
        print(f"KALIA params: {model.num_params():,} | device: {device} | world: {world}")
        print(f"doc_mask: {'on' if doc_mask else 'off'}")
        if crb_weight > 0 and cf_ds is not None:
            print(
                f"crb: weight {crb_weight} | margin {crb_margin} | "
                f"batch {crb_batch_size} | every {crb_every} | pairs {len(cf_ds)}"
            )
        if ip_ds is not None:
            print(
                f"ip: pairs {len(ip_ds)} | lm {ip_lm_weight} | state {ip_state_weight} "
                f"| div {ip_div_weight} | batch {ip_batch_size} | every {ip_every}"
            )
        schedule = train_cfg.get("lr_schedule", "cosine")
        if schedule == "wsd":
            print(
                f"lr schedule: wsd | stable until step "
                f"{max(train_cfg['warmup_steps'], train_cfg['max_steps'] - wsd_decay_steps(train_cfg)):,}"
                f" of {train_cfg['max_steps']:,} | decay shape {train_cfg.get('decay_shape', 'linear')}"
            )
        else:
            print(f"lr schedule: cosine to step {train_cfg['max_steps']:,}")

    optimizer = build_optimizer(model, train_cfg)
    scaler = torch.amp.GradScaler("cuda", enabled=is_cuda)

    start_step, tokens_seen = 0, 0
    # Where the LR schedule's step 0 sits. A fresh run starts at 0; a resumed
    # one rebases so the update gets its own warmup+decay. Bound here rather
    # than inside the resume branch: the first version put the else next to
    # `if ckpt_path.exists()` but it bound to the inner `if rewarm`, so a fresh
    # run reached the training loop with lr_origin unbound and 10 smoke tests
    # failed. The full suite is what caught it.
    lr_origin = 0
    ckpt_path = args.out_dir / "ckpt.pt"
    if resume_path is not None:
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        if "optimizer" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer"])
        else:
            # The public HF checkpoints are weights-only. A continued run
            # from those weights must start a fresh optimizer rather than
            # fail; this is the same optimizer the run would build at step 0.
            print("resume: checkpoint has no optimizer state; "
                  "starting a fresh optimizer")
        if "scaler" in ckpt and ckpt["scaler"]:
            scaler.load_state_dict(ckpt["scaler"])
        start_step, tokens_seen = ckpt["step"], ckpt["tokens"]
        # Schedule origin, for continual updates.
        #
        # A resumed run must NOT continue the source run's schedule. Resuming
        # v0.2.0 at step 4770 of 4770 makes base_lr_scale return min_lr_ratio
        # for every remaining step, so the LR sits at its decayed floor
        # forever -- which is exactly the condition Ibrahim et al. (2403.08763)
        # identify as the worst case for continual adaptation, and exactly what
        # the re-warm arm in Step 2 exists to test. Without this, the re-warm
        # arm would silently be a no-re-warm arm and the experiment would report
        # a null for a mechanism it never ran.
        #
        # `lr_step_origin` is where the new schedule's step 0 sits. The weights
        # resume; the clock does not. tokens_seen still accumulates across the
        # boundary so data accounting stays continuous.
        # `rewarm` decides the schedule origin, and it defaults to False.
        #
        # Two bugs met here, both of which would have made Step 2 compare two
        # identical arms and report a meaningless null:
        #
        # 1. The origin was rebased unconditionally, so the "no re-warm"
        #    control also restarted its warmup and climbed back to the same
        #    peak (measured: both arms peak at 0.00060).
        # 2. `rewarm` defaulted to True, so a plain `--resume` with no such key
        #    silently changed the schedule of every resumed run in the project.
        #    Resuming v0.2.0 mid-run used to continue its cosine; now it would
        #    have restarted it. That is a behaviour change to historical runs
        #    and must be opt-in.
        if train_cfg.get("rewarm", False):
            lr_origin = start_step
            if is_master:
                print("  LR schedule: re-warm from step 0 of the update budget")
        else:
            lr_origin = 0
            if is_master:
                print(
                    f"  LR schedule: continue the source run's cosine from "
                    f"step {start_step:,} (rewarm disabled)"
                )

    if world > 1:
        model = torch.nn.parallel.DistributedDataParallel(
            model, device_ids=[torch.cuda.current_device()]
        )

    # CL-1: replay keeps a fraction of each batch on the *original* corpus, which is
    # what prevents a continual run from eroding what it learned before. The shard
    # must be frozen data, not a slice of whatever is new today.
    # Kautilya: how often to re-estimate source weights. 0 disables reweighting,
    # leaving a *static* per-source mixture -- which is the registered control
    # arm, so the same code path serves both and only the cadence differs.
    adaptive_every = int(train_cfg.get("adaptive_every", 0))
    replay_prob = float(train_cfg.get("replay_prob", 0.0))
    if replay_prob > 0 and args.replay_bin is None:
        raise SystemExit("replay_prob > 0 requires --replay-bin pointing at a frozen shard")

    rev_cfg = config.get("reversal") or {}
    # The base dataset is only needed for the plain and replay paths. Constructing
    # it unconditionally meant a per-source run still required a train.bin that it
    # never reads -- so the arm could not be run against per-source shards alone,
    # which is the whole point of the arm. Decide first, then build.
    per_source_mode = bool(args.sources or args.source_bins or args.source_weights)

    def _build_base() -> TokenDataset:
        return TokenDataset(
            args.data_dir / "train.bin",
            model_cfg.context_len,
            reversal_prob=float(rev_cfg.get("prob", 0.0)),
            reversal_min_chunk=int(rev_cfg.get("min_chunk", 4)),
            reversal_max_chunk=int(rev_cfg.get("max_chunk", 16)),
        )

    base_train_ds = None if (per_source_mode and replay_prob <= 0) else _build_base()
    if replay_prob > 0:
        replay_ds = TokenDataset(args.replay_bin, model_cfg.context_len)
        # X29: the replay presentation order. "uniform" is the historical
        # random draw; krama/jata/ghana are the Vedic recitation orderings.
        replay_pattern = str(train_cfg.get("replay_pattern", "uniform"))
        if replay_pattern == "uniform":
            train_ds = MixtureDataset(base_train_ds, replay_ds, replay_prob=replay_prob)
        else:
            train_ds = PathaReplayDataset(
                base_train_ds, replay_ds, replay_prob=replay_prob,
                pattern=replay_pattern, seed=int(train_cfg["seed"]) + rank,
            )
        if is_master:
            print(f"replay: {replay_prob:.0%} of each batch from {args.replay_bin} "
                  f"(pattern: {replay_pattern})")
    elif per_source_mode:
        # Guard the parallel lists before zip(), which would silently truncate to
        # the shorter one and drop a source without saying so. A dropped source
        # changes the mixture, which is the one thing this arm is measuring.
        if not (args.sources and args.source_bins and args.source_weights):
            missing = [
                name
                for name, val in (
                    ("--sources", args.sources),
                    ("--source-bins", args.source_bins),
                    ("--source-weights", args.source_weights),
                )
                if not val
            ]
            raise SystemExit(
                f"Kautilya per-source training needs all three of --sources, "
                f"--source-bins, --source-weights; missing {missing}"
            )
        if len(args.sources) != len(args.source_bins):
            raise SystemExit(
                f"--sources has {len(args.sources)} entries but --source-bins has "
                f"{len(args.source_bins)}; they must correspond one-to-one"
            )
        # Kautilya arm (v0.3.0 Step 4): sample per source at runtime weights instead
        # of consuming the offline pre-blend from mix_bins.py. Mixing these two is
        # the mistake the pre-registration warns about -- an offline re-blend and a
        # runtime reweight are different experiments, and a run that silently did
        # both would be uninterpretable.
        source_weights = json.loads(args.source_weights or "{}")
        unknown = set(source_weights) - set(args.sources)
        if unknown:
            raise SystemExit(f"--source-weights names sources not in --sources: {sorted(unknown)}")
        missing = [n for n in args.sources if n not in source_weights]
        if missing:
            raise SystemExit(f"--source-weights is missing weights for: {sorted(missing)}")
        src_datasets = {
            name: TokenDataset(path, model_cfg.context_len)
            for name, path in zip(args.sources, args.source_bins)
        }
        train_ds = SourceMixtureDataset(
            sources=src_datasets,
            weights={n: float(source_weights[n]) for n in args.sources},
            seed=int(train_cfg["seed"]) + rank,
        )
        if is_master:
            probs = train_ds.probabilities()
            pretty = ", ".join(f"{n} {p:.1%}" for n, p in sorted(probs.items()))
            print(f"per-source mixture (Kautilya arm): {pretty}")
            if adaptive_every > 0:
                print(f"  reweighting every {adaptive_every} steps from held-out per-source loss")
    else:
        train_ds = base_train_ds
    if is_master and base_train_ds is not None and base_train_ds.reversal_prob > 0:
        print(
            f"reversal: prob {train_ds.reversal_prob} | chunks "
            f"{train_ds.reversal_min_chunk}-{train_ds.reversal_max_chunk}"
        )
    val_path = args.data_dir / "val.bin"
    val_ds = TokenDataset(val_path, model_cfg.context_len) if val_path.exists() else None
    # Multi-session runs must not replay the same windows. Seeding only with
    # (seed, rank) restarts the random stream at the same point every session,
    # so a 4-session run sees the same first ~240M tokens four times. Offset by
    # the absolute step so each resumed session draws a new stream.
    generator = torch.Generator().manual_seed(
        train_cfg["seed"] + rank + start_step
    )

    bytes_per_token = None
    if train_cfg.get("eval_bpb") and val_ds is not None and is_master:
        import tiktoken

        encoder = tiktoken.get_encoding("gpt2")
        bytes_per_token = compute_bytes_per_token(val_ds, encoder)
        print(f"eval: {bytes_per_token:.3f} bytes/token (bpB enabled)")

    ema_state = None
    if train_cfg.get("ema_decay", 0.0) > 0:
        raw = model.module if hasattr(model, "module") else model
        ema_state = {k: v.detach().clone().float() for k, v in raw.state_dict().items()}
        if is_master:
            print(f"EMA enabled (decay {train_cfg['ema_decay']})")

    log_path = args.out_dir / "train_log.csv"
    val_log_path = args.out_dir / "val_log.csv"
    per_source_path = args.out_dir / "per_source_log.csv"
    if is_master:
        args.out_dir.mkdir(parents=True, exist_ok=True)
        if not log_path.exists() or start_step == 0:
            with open(log_path, "w", newline="") as fh:
                csv.writer(fh).writerow(["step", "loss", "lr", "tokens", "elapsed_s"])
        if not val_log_path.exists() or start_step == 0:
            with open(val_log_path, "w", newline="") as fh:
                csv.writer(fh).writerow(["step", "val_loss", "bpb"])
        if adaptive_every > 0 and isinstance(train_ds, SourceMixtureDataset):
            if not per_source_path.exists() or start_step == 0:
                names = train_ds.source_names
                with open(per_source_path, "w", newline="") as fh:
                    csv.writer(fh).writerow(
                        ["step"]
                        + [f"loss_{n}" for n in names]
                        + [f"weight_{n}" for n in names]
                        + [f"strategy_{n}" for n in names]
                    )

    tokens_per_step = (
        train_cfg["micro_batch_size"] * train_cfg["grad_accum_steps"] * model_cfg.context_len * world
    )
    start_time = time.time()
    last_ckpt_time = start_time
    model.train()

    step = start_step
    decay_start = None
    decay_stop_scheduled = False
    # The step budget is measured from the *update's* origin, not from zero.
    #
    # A continual update resumes a finished checkpoint: v0.2.0 ends at step 4770
    # and the update config asks for max_steps 500. Interpreting that as "stop at
    # absolute step 500" means the loop condition `step < hard_max_steps` is false
    # on entry and the update silently trains for zero steps while still printing
    # "re-warm from step 0 of the update budget". Found by running a real resume,
    # not by reading the code -- the schedule rebasing looked correct in isolation.
    #
    # update_budget semantics, explicit and opt-in via `rewarm`: the run performs
    # max_steps steps *of update*, counted from lr_origin. Without `rewarm` the old
    # absolute behaviour is kept, because every historical run in this project
    # used max_steps as an absolute ceiling and silently changing that would alter
    # how v0.2.0 and its ablations were run.
    # Step budget, absolute or relative to the resume point.
    #
    # `--max-steps N` keeps its historical meaning: stop at absolute step N. The
    # smoke test asserts it (resume from 10 with --max-steps 20 ends at 20), and
    # changing it would silently alter how every resumed run in this project
    # behaves -- including runs already recorded.
    #
    # A continual update needs the opposite: "train N more steps". That is
    # `update_budget`, a config key, set on the v0.3.0 arms. Without it a resumed
    # v0.2.0 run with max_steps 500 trains zero steps, because step starts at 4770
    # and `step < hard_max_steps` is false on entry -- while still printing
    # "re-warm from step 0 of the update budget". Found by running a real resume.
    #
    # Two bugs met at the previous attempt and are both avoided here: the budget
    # was not gated on `rewarm` (so the no-re-warm control trained nothing, and
    # Step 2 would have compared one arm that moved against one that did not), and
    # the schedule origin was rebased unconditionally (so the control re-warmed
    # too, both arms peaking at 0.00060).
    update_budget = train_cfg.get("update_budget")
    if update_budget and start_step:
        hard_max_steps = start_step + int(update_budget)
        if is_master:
            print(
                f"update budget: {int(update_budget):,} steps from step {start_step:,}"
                f" -> hard stop {hard_max_steps:,}"
            )
    else:
        hard_max_steps = train_cfg["max_steps"]
    try:
        while step < hard_max_steps:
            stop_due = (args.max_minutes is not None
                        and (time.time() - start_time) / 60 >= args.max_minutes)
            if rank_zero_flag(stop_due, is_master, world, device):
                if is_master:
                    print("time budget reached; stopping cleanly")
                break

            optimizer.zero_grad(set_to_none=True)
            loss_total = 0.0
            cf_total = 0.0
            cf_batches = 0
            ip_total = 0.0
            ip_state_total = 0.0
            ip_div_total = 0.0
            ip_batches = 0
            t0 = time.time()
            for _ in range(train_cfg["grad_accum_steps"]):
                batch = train_ds.get_batch(
                    train_cfg["micro_batch_size"],
                    device,
                    generator,
                    return_masks=doc_mask,
                )
                if doc_mask:
                    x, y, attn_mask, loss_mask = batch
                else:
                    x, y = batch
                    attn_mask = loss_mask = None
                with torch.autocast(device_type=device_type, dtype=torch.float16, enabled=is_cuda):
                    _, loss = model(x, y, attn_mask=attn_mask, loss_mask=loss_mask)
                    if cf_ds is not None and crb_weight > 0 and step % crb_every == 0:
                        cf = cf_ds.get_batch(crb_batch_size, device, generator)
                        cf_model = model.module if hasattr(model, "module") else model
                        cf_loss = cf_model.counterfactual_loss(
                            cf.orig,
                            cf.edit,
                            cf.types,
                            cf.orig_mask,
                            cf.edit_mask,
                            margin=crb_margin,
                        )
                        loss = loss + crb_weight * cf_loss
                        cf_total += cf_loss.item()
                        cf_batches += 1
                    if (
                        ip_ds is not None
                        and ip_lm_weight > 0
                        and ip_every > 0
                        and step % ip_every == 0
                    ):
                        pair = ip_ds.get_batch(ip_batch_size, device, generator)
                        raw = model.module if hasattr(model, "module") else model
                        if ip_state_weight > 0 or ip_div_weight > 0:
                            ip_loss, ip_stats = raw.ip_loss(
                                pair, ip_lm_weight, ip_state_weight, ip_div_weight,
                            )
                            ip_state_total += ip_stats["state"]
                            ip_div_total += ip_stats["div"]
                        else:
                            # pairs/workspace arms: the same pair text as ordinary
                            # LM data, no state head.
                            _, ip_pair_loss = raw(
                                pair.x, pair.y,
                                attn_mask=pair.attn_mask,
                                loss_mask=pair.loss_mask,
                                token_mask=pair.token_mask,
                            )
                            ip_loss = ip_lm_weight * ip_pair_loss
                        loss = loss + ip_loss
                        ip_total += ip_loss.detach()
                        ip_batches += 1
                    loss = loss / train_cfg["grad_accum_steps"]
                scaler.scale(loss).backward()
                loss_total += loss.item()

            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), train_cfg["grad_clip"])
            scale = lr_scale(step - lr_origin, train_cfg, decay_start)
            lr = train_cfg["learning_rate"] * scale
            for group in optimizer.param_groups:
                group["lr"] = group["base_lr"] * scale
            updated = scaler_step_succeeded(scaler, optimizer)
            tokens_seen += tokens_per_step
            if not updated:
                if is_master:
                    print("optimizer update skipped due to non-finite gradients; retrying step")
                continue

            if ema_state is not None:
                raw = model.module if hasattr(model, "module") else model
                update_ema(ema_state, raw.state_dict(), train_cfg["ema_decay"])

            step += 1

            if is_master and step % train_cfg["log_interval"] == 0:
                elapsed = time.time() - t0
                tok_per_s = tokens_per_step / elapsed
                msg = (
                    f"step {step}/{train_cfg['max_steps']} | loss {loss_total:.4f} | "
                    f"lr {lr:.2e} | {tok_per_s:,.0f} tok/s"
                )
                if cf_batches:
                    msg += f" | cf {cf_total / cf_batches:.4f}"
                if ip_batches:
                    msg += f" | ip {float(ip_total / ip_batches):.4f}"
                    if ip_state_weight > 0:
                        msg += f" | ip_state {float(ip_state_total / ip_batches):.4f}"
                    if ip_div_weight > 0:
                        msg += f" | ip_div {float(ip_div_total / ip_batches):.4f}"
                print(msg)
                with open(log_path, "a", newline="") as fh:
                    csv.writer(fh).writerow(
                        [step, f"{loss_total:.4f}", f"{lr:.6e}", tokens_seen, f"{time.time() - start_time:.1f}"]
                    )

            # Kautilya reweighting. Runs on the eval boundary so the per-source
            # loss and the policy decision land in the same place as the val
            # curve, and so the cost is amortised rather than paid every step.
            #
            # Only master reweights, and the resulting weights are broadcast, so
            # every rank samples the same mixture. Reweighting per-rank would make
            # ranks disagree about the data they are training on.
            if (
                adaptive_every > 0
                and isinstance(train_ds, SourceMixtureDataset)
                and step > 0
                and step % adaptive_every == 0
            ):
                def reweight_on_master():
                    losses = per_source_loss(
                        model, train_ds, device, generator=generator,
                        batches=int(train_cfg.get("adaptive_batches", 4)),
                        batch_size=int(train_cfg.get("adaptive_batch_size", 16)),
                    )
                    applied = train_ds.update_weights_from_signal(
                        losses,
                        trend_window=int(train_cfg.get("adaptive_trend_window", 1)),
                        trend_eps=float(train_cfg.get("adaptive_trend_eps", 0.01)),
                        collapse_margin=float(train_cfg.get("adaptive_collapse_margin", 0.5)),
                    )
                    counts = strategy_counts(applied)
                    if per_source_path is not None:
                        with open(per_source_path, "a", newline="") as fh:
                            cw = csv.writer(fh)
                            cw.writerow(
                                [step]
                                + [f"{losses[n]:.4f}" for n in train_ds.source_names]
                                + [f"{train_ds.probabilities()[n]:.4f}" for n in train_ds.source_names]
                                + [applied[n] for n in train_ds.source_names]
                            )
                    probs = train_ds.probabilities()
                    detail = " ".join(f"{n}={probs[n]:.3f}" for n in train_ds.source_names)
                    strat = " ".join(f"{k}:{v}" for k, v in counts.items() if v)
                    print(f"step {step} | per-source loss " +
                          " ".join(f"{n}={losses[n]:.3f}" for n in train_ds.source_names))
                    print(f"step {step} | weights {detail} | {strat}")
                    return [probs[n] for n in train_ds.source_names]

                probabilities = rank_zero_call(is_master, world, reweight_on_master)
                if not is_master:
                    train_ds.set_probabilities(probabilities)

            if (
                val_ds is not None
                and train_cfg["eval_interval"] > 0
                and step % train_cfg["eval_interval"] == 0
            ):
                target = train_cfg.get("target_val_loss")
                def evaluate_on_master():
                    val_loss, val_bpb = evaluate(
                        model, val_ds, train_cfg["eval_steps"], bytes_per_token,
                        doc_mask=doc_mask,
                    )
                    msg = f"step {step} | val loss {val_loss:.4f}"
                    if val_bpb is not None:
                        msg += f" | bpB {val_bpb:.4f}"
                    print(msg)
                    row = [step, f"{val_loss:.4f}"]
                    if val_bpb is not None:
                        row.append(f"{val_bpb:.4f}")
                    with open(val_log_path, "a", newline="") as fh:
                        csv.writer(fh).writerow(row)
                    return val_loss

                val_loss = rank_zero_call(is_master, world, evaluate_on_master)
                if target is not None and decay_start is None and val_loss <= target:
                    decay_start = step
                    if is_master:
                        print(f"target val loss {target} reached at step {step}")
                if target is not None and decay_start is not None and not decay_stop_scheduled:
                    decay_stop_scheduled = True
                    extra = int(train_cfg.get("decay_steps_after_target", 0))
                    # Clamp against this run's own ceiling, not the config's
                    # absolute max_steps. For a continual run (update_budget)
                    # the absolute ceiling is already behind start_step, so
                    # min(max_steps, ...) would end the run on the spot
                    # instead of decaying.
                    hard_max_steps = min(hard_max_steps, decay_start + extra)
                    if is_master:
                        print(f"target reached: decaying {extra} steps, then stopping")

            if train_cfg["sample_interval"] > 0 and step % train_cfg["sample_interval"] == 0:
                rank_zero_call(is_master, world, lambda: print_sample(model, train_cfg["sample_tokens"]))

            due = train_cfg["checkpoint_interval_minutes"] > 0 and (
                time.time() - last_ckpt_time
            ) / 60 >= train_cfg["checkpoint_interval_minutes"]
            if rank_zero_flag(due, is_master, world, device):
                def checkpoint_on_master():
                    save_checkpoint(ckpt_path, model, optimizer, step, tokens_seen, config, scaler)
                    print(f"checkpoint saved at step {step}")
                    if args.hub_repo:
                        push_to_hub(ckpt_path, args.hub_repo, "checkpoints/ckpt.pt")
                        push_to_hub(log_path, args.hub_repo, "logs/train_log.csv")
                        push_to_hub(val_log_path, args.hub_repo, "logs/val_log.csv")

                rank_zero_call(is_master, world, checkpoint_on_master)
                last_ckpt_time = time.time()

        if is_master:
            save_checkpoint(ckpt_path, model, optimizer, step, tokens_seen, config, scaler)
            print(f"final checkpoint saved at step {step}")
            if args.hub_repo:
                push_to_hub(ckpt_path, args.hub_repo, "checkpoints/ckpt.pt")
                push_to_hub(log_path, args.hub_repo, "logs/train_log.csv")
                push_to_hub(val_log_path, args.hub_repo, "logs/val_log.csv")

            if ema_state is not None and val_ds is not None:
                raw = model.module if hasattr(model, "module") else model
                dtype = next(raw.parameters()).dtype
                backup = {k: v.detach().clone() for k, v in raw.state_dict().items()}
                raw.load_state_dict({k: v.to(dtype) for k, v in ema_state.items()})
                ema_loss, ema_bpb = evaluate(model, val_ds, train_cfg["eval_steps"], bytes_per_token, doc_mask=doc_mask)
                msg = f"EMA val loss {ema_loss:.4f}"
                if ema_bpb is not None:
                    msg += f" | bpB {ema_bpb:.4f}"
                print(msg)
                ema_path = args.out_dir / "ckpt_ema.pt"
                torch.save(
                    {"model": raw.state_dict(), "step": step, "tokens": tokens_seen, "config": config},
                    ema_path,
                )
                raw.load_state_dict(backup)
                print(f"EMA checkpoint saved to {ema_path}")
                if args.hub_repo:
                    push_to_hub(ema_path, args.hub_repo, "checkpoints/ckpt_ema.pt")
    finally:
        if world > 1:
            torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
