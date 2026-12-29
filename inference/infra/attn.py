# Added for the 4-Spark port (not part of the SandAI release).
"""Attention with sinks without the flash-attn package (no aarch64 wheel for the Sparks' torch).

The release takes FlashAttention's log-sum-exp and rescales each row by sigmoid(lse - sink). That is the same as one
more key per head whose logit is the sink and whose value is zero, which a stock attention kernel can do: q and k get
a few extra features that are zero on real keys, so real logits are unchanged, and the extra key scores exactly the
sink. ``MAGI2_ATTN`` picks the backend: auto (default), flash, sdpa, chunked.
"""

from __future__ import annotations

import os

import torch
import torch.nn.functional as F

_EXTRA = 8  # keeps the head dim a multiple of 8 for the fused kernels
_KEY = 8.0  # exact in bf16
_state = {"backend": None}


def _flash(q, k, v, sinks, valid):
    from flash_attn import flash_attn_func

    D = q.shape[-1]
    out, lse, _ = flash_attn_func(q[None, :valid], k[None, :valid], v[None, :valid], softmax_scale=D**-0.5, return_attn_probs=True)
    return out[0].float() * torch.sigmoid(lse[0].T - sinks.float())[..., None]


def _augment(q, k, v, sinks):
    """q [S, H, D], k / v [S, G, D] -> [1, H, S(+1), D + _EXTRA] with the sink as one more key."""
    S, H, D = q.shape
    G = k.shape[1]
    scale = D**-0.5
    want = sinks.float() / (_KEY * scale)
    hi = want.to(q.dtype)
    lo = (want - hi.float()).to(q.dtype)
    qx = q.new_zeros(S, H, _EXTRA)
    qx[:, :, 0], qx[:, :, 1] = hi, lo
    q2 = torch.cat([q, qx], -1)
    k2 = torch.cat([k, k.new_zeros(S, G, _EXTRA)], -1)
    sink_key = k.new_zeros(1, G, D + _EXTRA)
    sink_key[:, :, D], sink_key[:, :, D + 1] = _KEY, _KEY
    k2 = torch.cat([k2, sink_key])
    v2 = torch.cat([torch.cat([v, v.new_zeros(S, G, _EXTRA)], -1), v.new_zeros(1, G, D + _EXTRA)])
    r = H // G
    if r > 1:
        k2, v2 = k2.repeat_interleave(r, dim=1), v2.repeat_interleave(r, dim=1)
    return q2.transpose(0, 1)[None], k2.transpose(0, 1)[None], v2.transpose(0, 1)[None], scale


def _sdpa(q, k, v, sinks, valid):
    from torch.nn.attention import SDPBackend, sdpa_kernel

    D = q.shape[-1]
    q2, k2, v2, scale = _augment(q[:valid], k[:valid], v[:valid], sinks)
    # Never the math kernel: it builds the whole rows x rows matrix.
    with sdpa_kernel([SDPBackend.FLASH_ATTENTION, SDPBackend.EFFICIENT_ATTENTION]):
        out = F.scaled_dot_product_attention(q2, k2, v2, scale=scale)
    return out[0].transpose(0, 1)[..., :D].float()


def _chunked(q, k, v, sinks, valid, budget: int = 1 << 28):
    """Exact, in query chunks; slow, the fallback and the reference."""
    S, H, D = q.shape
    G = k.shape[1]
    r = H // G
    scale = D**-0.5
    q = q[:valid]
    kh = k[:valid].transpose(0, 1)  # [G, S, D]
    vh = v[:valid].transpose(0, 1).float()
    out = torch.empty(valid, H, D, dtype=torch.float32, device=q.device)
    step = max(1, budget // max(1, valid * r))
    sink = sinks.float().view(G, r, 1, 1)
    for g in range(G):
        for a in range(0, valid, step):
            qc = q[a : a + step, g * r : (g + 1) * r].transpose(0, 1)  # [r, c, D]
            logits = torch.matmul(qc.float(), kh[g].float().transpose(0, 1)) * scale  # [r, c, S], fp32
            logits = torch.cat([logits, sink[g].expand(r, logits.shape[1], 1)], -1)
            p = torch.softmax(logits, -1)[..., :-1]
            out[a : a + step, g * r : (g + 1) * r] = torch.matmul(p, vh[g]).transpose(0, 1)
    return out


_BACKENDS = {"flash": _flash, "sdpa": _sdpa, "chunked": _chunked}


def attention_with_sinks(q, k, v, sinks, valid: int) -> torch.Tensor:
    """Same contract as the release: q [S, H, D], k / v [S, G, D] bf16, sinks [H]; padding rows output zeros."""
    S, H, D = q.shape
    name = _state["backend"] or os.environ.get("MAGI2_ATTN", "auto")
    if name == "auto":
        for cand in ("flash", "sdpa", "chunked"):
            try:
                out = _BACKENDS[cand](q, k, v, sinks, valid)
                name = cand
                break
            except Exception as exc:  # noqa: BLE001 - try the next kernel
                print(f"[magi2] attention backend {cand} unavailable: {type(exc).__name__}: {str(exc)[:120]}", flush=True)
        else:
            raise RuntimeError("no attention backend works")
        _state["backend"] = name
        print(f"[magi2] attention backend: {name}", flush=True)
    else:
        out = _BACKENDS[name](q, k, v, sinks, valid)
    return torch.cat([out.to(q.dtype), out.new_zeros(S - valid, H, D, dtype=q.dtype)])


def plain_attention(q, k, v):
    """flash_attn_func(q, k, v) for [B, N, H, D] inputs (the audio VAE)."""
    try:
        from flash_attn import flash_attn_func

        return flash_attn_func(q, k, v)
    except ImportError:
        out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))
        return out.transpose(1, 2)
