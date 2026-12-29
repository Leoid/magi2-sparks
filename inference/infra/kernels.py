# Added for the 4-Spark port (not part of the SandAI release).
"""Fused GPU kernels (Triton) for the element-wise work between the expert layers' matrix products.

swiglu_scaled(gate_up [R, 2f] bf16, scale [R] fp32) -> [R, f] bf16
    the release's clamped SwiGLU of (gate | up) * scale, computed in fp32 and rounded once to bf16: one pass over the
    data instead of about ten temporaries. Falls back to plain torch when Triton is not usable.
"""

from __future__ import annotations

import glob
import os
import sysconfig

import torch

_kernel = None
_tried = False


def _python_headers() -> None:
    """Triton builds a small helper that needs Python.h, which a uv-made Python lacks. Point MAGI2_PYINCLUDE at a
    folder that holds ``python3.x/Python.h``; failing that, a copy shipped by the multi-Spark H3 kit is looked for."""
    inc = sysconfig.get_paths().get("include") or ""
    if os.path.exists(os.path.join(inc, "Python.h")):
        return
    places = [os.path.join(os.environ["MAGI2_PYINCLUDE"], "python3.*", "Python.h")] if os.environ.get("MAGI2_PYINCLUDE") else []
    places.append(os.path.expanduser("~/h3/custom_nodes/*/pyinclude/python3.*/Python.h"))
    for found in (f for place in places for f in glob.glob(place)):
        base = os.path.dirname(os.path.dirname(found))
        add = os.pathsep.join([os.path.dirname(found), base])
        os.environ["CPATH"] = add + (os.pathsep + os.environ["CPATH"] if os.environ.get("CPATH") else "")
        return


def _build():
    global _kernel, _tried
    _tried = True
    if os.environ.get("MAGI2_FUSED") == "0":
        return
    try:
        _python_headers()
        import triton
        import triton.language as tl

        @triton.jit
        def swiglu(gu, out, scale, F: tl.constexpr, BLOCK: tl.constexpr):
            row = tl.program_id(0).to(tl.int64)
            cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
            keep = cols < F
            s = tl.load(scale + row)
            base = gu + row * (2 * F)
            gate = tl.load(base + cols, mask=keep, other=0.0).to(tl.float32) * s
            lin = tl.load(base + F + cols, mask=keep, other=0.0).to(tl.float32) * s
            gate = tl.minimum(gate, 7.0)
            lin = tl.minimum(tl.maximum(lin, -7.0), 7.0)
            y = gate * tl.sigmoid(1.702 * gate) * (lin + 1.0)
            tl.store(out + row * F + cols, y.to(tl.bfloat16), mask=keep)

        _kernel = swiglu
    except Exception as exc:  # noqa: BLE001
        print(f"[magi2] fused kernels unavailable ({type(exc).__name__}: {str(exc)[:120]}); using plain torch", flush=True)


def swiglu_reference(gate_up: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    f = gate_up.shape[-1] // 2
    s = scale.float()[:, None]
    gate, lin = (gate_up[:, :f].float() * s).clamp(max=7.0), (gate_up[:, f:].float() * s).clamp(-7.0, 7.0)
    return (gate * torch.sigmoid(1.702 * gate) * (lin + 1)).to(gate_up.dtype)


def swiglu_scaled(gate_up: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    global _kernel
    if not _tried:
        _build()
    if _kernel is None or gate_up.dtype != torch.bfloat16 or not gate_up.is_cuda or not gate_up.is_contiguous():
        return swiglu_reference(gate_up, scale)
    rows, two_f = gate_up.shape
    f = two_f // 2
    out = torch.empty(rows, f, dtype=torch.bfloat16, device=gate_up.device)
    if rows == 0:
        return out
    block = 1024
    try:
        _kernel[(rows, -(-f // block))](gate_up, out, scale.float().contiguous(), F=f, BLOCK=block)
    except Exception as exc:  # noqa: BLE001
        print(f"[magi2] fused SwiGLU failed ({type(exc).__name__}: {str(exc)[:160]}); using plain torch", flush=True)
        _kernel = None
        return swiglu_reference(gate_up, scale)
    return out
