"""Strict Kaggle inference loader for one verified X64 research delta."""
import hashlib
from pathlib import Path

from tools.foundation_eval import CHECKPOINTS
from tools.x64_decision import decide


def check_file(path, expected):
    with Path(path).open("rb") as f:
        if hashlib.file_digest(f,"sha256").hexdigest()!=expected:
            raise ValueError(f"Wrong artifact: {path}")


def load(base_path,delta_path,report,device="cpu"):
    """Load one enabled, full-recompute module. Keep the serving cache disabled."""
    import torch
    from model import GPT,GPTConfig
    from tools.x64_architecture import Retrofit

    parent=CHECKPOINTS["original"][2]
    if report["parent"]!=parent or not decide(report)["passed"]:
        raise ValueError("Ineligible retrofit")
    check_file(base_path,parent)
    check_file(delta_path,report["delta_sha"])
    ck=torch.load(base_path,map_location="cpu",weights_only=False)
    core=GPT(GPTConfig(**ck["config"]["model"]))
    core.load_state_dict(ck["model"],strict=True)
    del ck
    delta=torch.load(delta_path,map_location="cpu",weights_only=True)
    if (delta["parent"],delta["arm"],delta["seed"])!=(parent,report["arm"],report["seed"]):
        raise ValueError("Wrong delta lineage")
    net=Retrofit(core,delta["arm"])
    extra=net.delta()
    if set(extra)!=set(delta["extra"]):
        raise ValueError("Unexpected delta keys")
    with torch.no_grad():
        for k,p in extra.items():
            src=delta["extra"][k]
            if p.shape!=src.shape or p.dtype!=src.dtype or not src.isfinite().all():
                raise ValueError(k)
            p.copy_(src)
    return net.requires_grad_(False).eval().to(device)
