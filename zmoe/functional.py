"""This module defines moe_ffn, the layer as a function of its weights.

    y = moe_ffn(x, topk_ids, topk_weights, gate, up, down)

For each set of weights the kernel needs state, which consists of compiled kernels, work buffers
and, for bf16 weights, a copy in its own load order. The function keeps that state in a cache of
`CACHE_SIZE` layers. For a layer that lives as long as its model, hold a `zmoe.MoEFFN`.
"""

from __future__ import annotations

from collections import OrderedDict

from torch import Tensor

from zmoe.nn import MoEFFN, stamp

CACHE_SIZE = 4
_cache: OrderedDict[tuple, tuple[list, MoEFFN, tuple]] = OrderedDict()


def moe_ffn(
    x: Tensor,
    topk_ids: Tensor,
    topk_weights: Tensor,
    gate: Tensor,
    up: Tensor,
    down: Tensor,
    *,
    expert_mask: Tensor | None = None,
    weight_format: str = "bf16",
    fast: bool = False,
    grid: int | None = None,
    out: Tensor | None = None,
    backend: str = "auto",
) -> Tensor:
    """y [M, H] in bf16 for x [M, H], routes [M, K] and weights gate, up [E, I, H], down [E, H, I].

    The arguments are those of `MoEFFN.from_weights` and `MoEFFN.forward`. `fast` applies to
    `weight_format="mxfp4"`, which quantizes the weights at the first call.

    The cache is keyed on the addresses and shapes of the three weight tensors and holds their
    version counters, so a tensor changed in place gets a new layer at the next call. An entry
    keeps its weights alive, and on the kernel a bf16 entry also holds the kernel's copy of them,
    as many bytes again. The fifth set of weights evicts the one used longest ago, and
    `clear_cache()` drops all of them.
    """
    weights, top_k = (gate, up, down), topk_ids.shape[-1]
    stamps = [stamp(w) for w in weights]
    key = (*((address, w.shape) for (address, _), w in zip(stamps, weights)), top_k, weight_format, fast, backend)
    versions = [version for _, version in stamps]
    entry = _cache.get(key)
    if entry is None or entry[0] != versions:
        layer = MoEFFN.from_weights(gate, up, down, top_k=top_k, weight_format=weight_format, fast=fast, backend=backend)
        entry = _cache[key] = (versions, layer, weights)  # the tensors are held: a live tensor keeps its address
        while len(_cache) > CACHE_SIZE:
            _cache.popitem(last=False)
    _cache.move_to_end(key)
    return entry[1](x, topk_ids, topk_weights, expert_mask=expert_mask, grid=grid, out=out)


def clear_cache() -> None:
    """Drop every cached layer, and with it the kernel's state and the references to the weights."""
    _cache.clear()
