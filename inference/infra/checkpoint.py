# Copyright (c) 2026 SandAI. All Rights Reserved.
#
# Use of this source code is governed by the license in the LICENSE file at the root of this repository.
#
# Modified for the 4-Spark port: reads through inference.infra.source (local directory or the head's weight server)
# and understands NVFP4 checkpoints, whose weights stay packed in memory.

"""Building a MAGI-2 model from a released checkpoint.

A checkpoint is a directory of ``*.safetensors`` shards holding every tensor whole, under the model's parameter names.
The MoE expert tensors hold every head, head-major ([num_heads * num_experts, ...]); each rank reads only its heads'
rows (:class:`inference.model.magi2.MultiHeadMoE`), and the heads padded for expert parallelism are zeros.

In an NVFP4 checkpoint a quantised weight ``X`` is stored as ``X.weight`` (packed codes), ``X.weight_scale`` (block
scales) and ``X.weight_scale_2`` (one scale per matrix); ordinary linears already end in ``.weight``.
"""

from __future__ import annotations

import os
import time

import torch

from inference.common.magi2_config import ModelConfig
from inference.infra.source import Shards, open_source
from inference.model.magi2 import Magi2Transformer, MultiHeadMoE
from inference.utils import print_rank_0

_ROUTER_ROWS = ("router.weight", "router.expert_bias")
_QUANT_SUFFIX = {"q": ".weight", "b": ".weight_scale", "s": ".weight_scale_2"}


def _locate(model: Magi2Transformer, name: str) -> tuple[str, tuple[int, int] | None]:
    """The checkpoint key of a state-dict entry and, for MoE tensors, the rows this rank holds."""
    prefix, sep, local = name.partition(".moe_mlp.")
    if sep:
        moe: MultiHeadMoE = model.get_submodule(prefix + ".moe_mlp")
        E = moe.num_experts
        if local in _ROUTER_ROWS:
            return name, (0, moe.num_heads * E)
        first, last = moe.head_start, min(moe.head_start + moe.local_heads, moe.num_heads)
        rows = (first * E, max(first, last) * E)
        if local in ("W_gate_up", "W_down"):
            return name, rows
        base, kind = local.rsplit("_", 1)  # W_gate_up_q / _b / _s
        return f"{prefix}.moe_mlp.{base}{_QUANT_SUFFIX[kind]}", rows
    for tail, suffix in (("qweight", ".weight"), ("qblock", ".weight_scale"), ("qscale", ".weight_scale_2")):
        if name.endswith("." + tail):
            return name[: -len(tail) - 1] + suffix, None
    return name, None


def packed_parts(shards: Shards) -> tuple[bool, bool]:
    """(experts packed, dense packed). A directory may mix the two: a full-precision file of the dense weights
    beside packed shards (the first file to name a tensor wins, see Shards)."""
    experts = any(key.endswith(".moe_mlp.W_gate_up.weight_scale") for key in shards.tensors)
    dense = any(
        key.endswith(".linear_qkv.weight_scale") and shards.tensors[key[: -len("_scale")]][1] == "U8"
        for key in shards.tensors
    )
    return experts, dense


@torch.no_grad()
def load_model(config: ModelConfig, ckpt_dir: str, device: torch.device) -> Magi2Transformer:
    """Build the model on ``device`` and fill it from ``ckpt_dir`` (or ``$MAGI2_WEIGHTS``, e.g. tcp://10.0.0.1:29700);
    every parameter and buffer must be found."""
    began = time.time()
    shards = Shards(open_source(os.environ.get("MAGI2_WEIGHTS") or ckpt_dir))
    experts_packed, dense_packed = packed_parts(shards)
    config = config.model_copy(update={"nvfp4": experts_packed, "nvfp4_dense": dense_packed})
    with torch.device("meta"):
        model = Magi2Transformer(config)
    model.to_empty(device=device)
    model.reset_buffers()

    targets = model.state_dict()
    located = {name: _locate(model, name) for name in targets}
    missing = sorted(key for key, _ in located.values() if key not in shards)
    if missing:
        raise KeyError(f"{len(missing)} tensors missing from the checkpoint, e.g. {missing[:5]}")
    total = 0
    # In file order, so a local disk reads forward.
    for name in sorted(targets, key=lambda n: shards.tensors[located[n][0]][::3]):
        key, rows = located[name]
        target = targets[name]
        tensor = shards.read(key, rows)
        if rows is not None and tensor.shape[0] < target.shape[0]:
            tensor = torch.cat([tensor, tensor.new_zeros(target.shape[0] - tensor.shape[0], *tensor.shape[1:])])
        if tensor.shape != target.shape or tensor.dtype != target.dtype:
            raise ValueError(f"{name}: checkpoint {tuple(tensor.shape)} {tensor.dtype}, model {tuple(target.shape)} {target.dtype}")
        target.copy_(tensor)
        total += tensor.numel() * tensor.element_size()
        del tensor
    took = time.time() - began
    print_rank_0(
        f"[magi2] loaded {len(targets)} tensors ({total / 2**30:.1f} GiB; experts {'NVFP4' if config.nvfp4 else 'bf16'}, "
        f"other weights {'NVFP4' if config.nvfp4_dense else 'full precision'}) "
        f"in {took:.0f} s ({total / 2**30 / max(took, 1e-9):.2f} GiB/s)"
    )
    return model.eval()
