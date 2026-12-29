# Added for the 4-Spark port (not part of the SandAI release).
"""Where a step's time goes: MAGI2_PROFILE=1 prints a per-step breakdown on rank 0 (costs a GPU sync per section)."""

from __future__ import annotations

import os
import time
from contextlib import contextmanager

import torch

ON = os.environ.get("MAGI2_PROFILE") == "1"
_acc: dict[str, float] = {}


@contextmanager
def timed(name: str):
    if not ON:
        yield
        return
    torch.cuda.synchronize()
    began = time.perf_counter()
    try:
        yield
    finally:
        torch.cuda.synchronize()
        _acc[name] = _acc.get(name, 0.0) + time.perf_counter() - began


def report() -> str:
    """The sections since the last report, longest first; empty when profiling is off."""
    text = ", ".join(f"{k} {v:.1f}" for k, v in sorted(_acc.items(), key=lambda kv: -kv[1]))
    _acc.clear()
    return text
