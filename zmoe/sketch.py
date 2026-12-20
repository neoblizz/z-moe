"""This module is a slow implementation of the algorithm of Z-MoE in plain torch.

    y_t = sum_e g_te * W2_e (silu(Wg_e x_t) * (Wu_e x_t))

moe_ffn_sketch() computes this sum the way the kernel schedules it, in the order docs/02-the-idea.md and
docs/03-the-kernel.md tell it:

  1. Sort the routes into tiles.  A tile is one expert and a block of its token rows.
  2. Cut the work line, the 64-neuron units of all tiles, into one range per rank of the grid (zmoe.plan).
  3. Every rank computes, for the neurons of each of its pieces, the gate and up products, the activation,
     h rounded to bf16, then the down product in fp32 into a slab, the partial output that only this piece
     writes.
  4. The reducers sum the slabs into y.  For every token they add its routes in slot order, each scaled by its
     routing weight, in fp32, and round the sum to bf16.

No step reads what another rank wrote before step 4, which is why the kernel needs no atomics, and any grid
from 1 upward gives the same y within the tolerance of zmoe.reference.

This is a model of the schedule, and it is not the kernel.  The ranks run one after the other, nothing is
timed, and torch adds the terms of a dot product in its own order, so the bits of y can differ from the
device's.  It runs on a laptop in seconds for a few hundred tokens of a small layer.

The sketch deliberately computes the gate and up products in fp64, so that h rounds to bf16 exactly as
zmoe.reference rounds it.  The kernel accumulates them in fp32.  A neuron whose exact h lies within that
rounding error of the midpoint between two bf16 values can then round to the other value and move a few
elements of its token outside the tolerance.  On the device 112 of the 350 rows of the correctness matrix
contain such elements.  The down products and the sums of the reducers are fp32 here as on the device.

    >>> import torch
    >>> from zmoe.sketch import moe_ffn_sketch
    >>> E, K, H, I, M = 8, 2, 64, 128, 5
    >>> x = torch.randn(M, H).to(torch.bfloat16)
    >>> gate, up = (torch.randn(E, I, H).mul(H**-0.5).to(torch.bfloat16) for _ in range(2))
    >>> down = torch.randn(E, H, I).mul(I**-0.5).to(torch.bfloat16)
    >>> ids = torch.tensor([[0, 1], [2, 3], [4, 5], [6, 7], [0, 2]])
    >>> y, rec = moe_ffn_sketch(x, ids, torch.rand(M, K), gate, up, down, g=7)
    >>> y.shape, rec.plan.seams, rec.slabs, rec.slab_bytes
    (torch.Size([5, 64]), 3, 11, 3328)
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from zmoe.plan import NEURONS, Plan, plan_topk


@dataclass(frozen=True)
class Record:
    """What a sketched call did, next to its output."""

    plan: Plan  # the plan of the call: print it to see one lane per workgroup
    slabs: int  # slabs written, one per piece
    slab_bytes: int  # their bytes: rows of the tile x H fp32 values per slab


def moe_ffn_sketch(x, topk_ids, topk_weights, gate, up, down, g=None, **plan_kw):
    """Compute the layer for M tokens on a grid of g workgroups and return (y, Record).

    All tensors are on the CPU.  x is [M, H] in bf16, topk_ids and topk_weights are [M, K], gate and up are
    [E, I, H] and down is [E, H, I].  The grid g works as in zmoe.plan.plan, where None is the kernel's own
    grid of 256 workgroups, of which the grid rule chooses how many work.  Keywords in plan_kw go to
    zmoe.plan.plan, for example bm=64 or direct=False.  The result y is [M, H] in bf16.

    The K ids of a token must be distinct.  The kernel computes a call that breaks this a second time with the
    weights of the duplicates added up, and the sketch raises instead.  An id outside [0, E) is a route to no
    expert, as in the kernel."""
    M, H = x.shape
    K, E, I = topk_ids.shape[1], gate.shape[0], gate.shape[1]  # noqa: E741
    if H % 32 or I % NEURONS:
        raise ValueError(f"H = {H} must be a multiple of 32 and I = {I} a multiple of {NEURONS}")
    ids = [[e if 0 <= e < E else -1 for e in token] for token in topk_ids.tolist()]  # -1: a route to no expert
    if any(len({e for e in token if e >= 0}) < sum(e >= 0 for e in token) for token in ids):
        raise ValueError("a token names an expert twice")
    p = plan_topk(ids, E, g, I=I, H=H, **plan_kw)

    # 1. Sort the routes into tiles.  Row r of an expert is its r-th token in token order; the plan says in
    #    which tile and at which row it sits.
    tokens = [[0] * rows for _, rows in p.tiles]  # tile -> the token of each of its rows
    where = {}  # (token, slot) -> (tile, row of the tile)
    count = [0] * E
    for t in range(M):
        for s, e in enumerate(ids[t]):
            if e >= 0:
                tile, row = p.place(e, count[e])
                count[e] += 1
                tokens[tile][row] = t
                where[t, s] = (tile, row)

    # 2. and 3. Every rank computes its pieces.  On the device the ranks run at the same time; here they run
    #    one after the other, and the result is the same because no piece reads what another one wrote.
    xd, slabs = x.double(), {}
    for w in range(p.workers):
        for tile, a, b in p.pieces(w):
            e = p.tiles[tile][0]
            rows = xd[tokens[tile]]  # the token rows of the tile, [rows, H]
            j = slice(a * NEURONS, b * NEURONS)  # the neurons of the piece
            h = torch.nn.functional.silu(rows @ gate[e, j].double().T) * (rows @ up[e, j].double().T)
            h = h.float().to(torch.bfloat16).float()  # the kernel stores h as bf16 between its two phases
            index = p.slab(tile, w)
            assert index not in slabs, "two pieces wrote one slab"
            slabs[index] = h @ down[e][:, j].float().T  # fp32, [rows, H]: this piece's partial output

    # 4. The reducers sum the slabs into y.  Reducer rho owns a share of the 64-byte lines of y (32 bf16
    #    values each).  A share is cut into segments at the token rows; in a segment the routes of the token
    #    are added in slot order, and a route adds the slabs of every writer of its tile.
    y = torch.zeros(M, H)
    for rho in range(p.reducers):
        lo, hi = (32 * line for line in p.share(rho))
        while lo < hi:
            t, c = divmod(lo, H)
            n = min(H - c, hi - lo)
            acc = torch.zeros(n)
            for s in range(K):
                if (t, s) in where:
                    tile, row = where[t, s]
                    first, writers = p.writers(tile)
                    part = sum(slabs[p.slab(tile, w)][row, c : c + n] for w in range(first, first + writers))
                    acc += topk_weights[t, s].float() * part
            y[t, c : c + n] = acc
            lo += n
    return y.to(torch.bfloat16), Record(p, len(slabs), sum(4 * s.numel() for s in slabs.values()))
