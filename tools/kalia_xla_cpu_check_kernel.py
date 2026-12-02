"""Kaggle CPU: check whether torch_xla is available for an XLA-on-CPU smoke."""

from __future__ import annotations

import torch

print("torch", torch.__version__, flush=True)
try:
    import torch_xla
    print("torch_xla", torch_xla.__version__, flush=True)
    import torch_xla.core.xla_model as xm
    print("xla devices", xm.get_xla_supported_devices(), flush=True)
except Exception as exc:  # noqa: BLE001 - diagnostic
    print("torch_xla unavailable:", type(exc).__name__, exc, flush=True)
