# Added for the 4-Spark port (not part of the SandAI release).
"""NVFP4 weights kept packed in memory and expanded to bf16 only while a layer uses them.

Storage (Comfy-Kitchen layout, as written by the quantised checkpoint): ``packed`` uint8 [rows, cols / 2] with the
even column in the high nibble (E2M1 codes), ``block`` E4M3 scales, one per 16 columns, in cuBLAS tiled order, and one
fp32 ``scale`` per matrix. value = e2m1(code) * block * scale.
"""

from __future__ import annotations

import functools

import torch

_LEVELS = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


@functools.lru_cache(maxsize=1)
def _kitchen():
    """Comfy-Kitchen's fused CUDA decoder, if this machine has one."""
    try:
        import comfy_kitchen as ck

        backend = ck.list_backends().get("cuda", {})
        if backend.get("available") and not backend.get("disabled"):
            return ck.dequantize_nvfp4
    except Exception:
        pass
    return None


def untile(block: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """Tiled E4M3 block scales [..., pr, pc] -> row-major uint8 [..., rows, cols]."""
    pr, pc = block.shape[-2:]
    lead = block.shape[:-2]
    raw = block.view(torch.uint8).reshape(*lead, pr // 128, pc // 4, 32, 4, 4)
    n = len(lead)
    raw = raw.permute(*range(n), n, n + 3, n + 2, n + 1, n + 4)
    return raw.reshape(*lead, pr, pc)[..., :rows, :cols]


def dequant_reference(packed: torch.Tensor, block: torch.Tensor, scale: torch.Tensor, dtype=torch.bfloat16):
    """Plain-torch decode of one matrix [rows, cols / 2]; the definition the fast path is checked against."""
    rows, half = packed.shape
    cols = half * 2
    s = untile(block, rows, cols // 16).contiguous().view(torch.float8_e4m3fn).float() * scale.float()
    table = torch.tensor(_LEVELS + tuple(-v for v in _LEVELS), dtype=torch.float32, device=packed.device)
    codes = torch.stack((packed >> 4, packed & 15), dim=-1).reshape(rows, cols // 16, 16)
    values = table[codes.int()] * s.unsqueeze(-1)
    return values.reshape(rows, cols).to(dtype)


def dequant(packed: torch.Tensor, block: torch.Tensor, scale: torch.Tensor, dtype=torch.bfloat16) -> torch.Tensor:
    """One matrix [rows, cols / 2] packed -> [rows, cols] ``dtype``."""
    fast = _kitchen() if packed.is_cuda else None
    if fast is not None:
        return fast(packed, scale, block, output_type=dtype)
    return dequant_reference(packed, block, scale, dtype)
