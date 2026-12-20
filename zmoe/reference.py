"""This module defines the MoE feed-forward layer in plain torch and the rule that says when an
output is correct.

    y_t = sum_e g_te * W2_e (silu(Wg_e x_t) * (Wu_e x_t))

`moe_ffn_reference` evaluates the formula in fp64, one expert at a time. `tolerance` compares an
output with it element by element. `explain_ties` judges the elements that `tolerance` counts as
outside. It tests whether they come from rounding ties of the intermediate h, which the kernel has
by design. Every correctness claim about the kernel is made with these three functions, and they
run on any machine that has torch.
"""

from __future__ import annotations

import torch
from torch import Tensor


def moe_ffn_reference(
    x: Tensor,
    topk_ids: Tensor,
    topk_weights: Tensor,
    gate: Tensor,
    up: Tensor,
    down: Tensor,
    *,
    expert_mask: Tensor | None = None,
    round_h: bool = True,
    dtype: torch.dtype = torch.float64,
) -> Tensor:
    """Evaluate the layer for M tokens and return y [M, H] in `dtype`.

    x is [M, H], topk_ids and topk_weights are [M, K], gate and up are [E, I, H] and down is
    [E, H, I]. A route whose expert id is below 0, or whose expert `expert_mask` [E] marks with 0,
    contributes nothing.

    The kernel stores the intermediate h = silu(Wg x) * (Wu x) as bf16 between its two phases.
    With `round_h` the reference rounds h the same way, so the comparison measures the kernel's
    arithmetic and leaves out the rounding it has by design. Pass `round_h=False` for the formula
    as written.
    """
    ids = topk_ids
    if expert_mask is not None:
        ids = torch.where(expert_mask.to(ids.device)[ids.clamp_min(0).long()] != 0, ids, -1)
    y = torch.zeros((x.shape[0], down.shape[1]), dtype=dtype, device=x.device)
    xd = x.to(dtype)
    for e in torch.unique(ids).tolist():
        if e < 0:
            continue
        rows, slots = torch.nonzero(ids == e, as_tuple=True)
        xe = xd[rows]
        h = torch.nn.functional.silu(xe @ gate[e].to(dtype).T) * (xe @ up[e].to(dtype).T)
        if round_h:
            h = h.float().to(torch.bfloat16).to(dtype)
        y.index_add_(0, rows, topk_weights[rows, slots].to(dtype)[:, None] * (h @ down[e].to(dtype).T))
    return y


def tolerance(y: Tensor, y_ref: Tensor) -> dict:
    """Compare an output y with the fp64 reference y_ref, element by element.

    An element is inside the tolerance when

        |y - bf16(y_ref)| <= 2 ulp_bf16(y_ref) + 1e-3 rms(y_ref)

    where bf16(.) rounds to bfloat16, ulp_bf16 is the spacing of bfloat16 values at the magnitude
    of that reference element, and the rms is taken over all of y_ref.

    Returns a dict: `n_bad` (elements outside the tolerance), `nan` (y holds a NaN), `max_abs`
    (largest |y - bf16(y_ref)|), `rel_rms` (rms of y - y_ref over rms of y_ref), `cos` (cosine
    similarity of y and y_ref) and `rms_ref`. An output passes when `n_bad` is 0 and `nan` is
    False. A count above 0 on the kernel is judged by `explain_ties` before it is called an error.
    """
    yk = y.double().view_as(y_ref)
    ref_bf16 = y_ref.float().to(torch.bfloat16).double()
    diff = (yk - ref_bf16).abs()
    rms = y_ref.pow(2).mean().sqrt()
    ulp = torch.pow(2.0, torch.floor(torch.log2(ref_bf16.abs().clamp_min(1e-30))) - 7)
    allowed = 2 * ulp + 1e-3 * rms
    cos = torch.nn.functional.cosine_similarity(yk.flatten(), y_ref.flatten(), dim=0)
    return {
        "max_abs": float(diff.max()),
        "rel_rms": float((yk - y_ref).pow(2).mean().sqrt() / rms),
        "cos": float(cos),
        "n_bad": int((diff > allowed).sum()),
        "nan": bool(torch.isnan(yk).any()),
        "rms_ref": float(rms),
    }


TIE_WINDOW = 0.03  # a neuron is a candidate when its exact h is within this many bf16 steps of a rounding tie
TIE_FAR = 1e-3  # a flip is accepted only this near to the tie


def explain_ties(
    y: Tensor,
    y_ref: Tensor,
    x: Tensor,
    topk_ids: Tensor,
    topk_weights: Tensor,
    gate: Tensor,
    up: Tensor,
    down: Tensor,
    *,
    window: float = TIE_WINDOW,
    far: float = TIE_FAR,
    max_flips: int = 4,
    min_effect: float = 1e-4,
) -> dict:
    """Test whether the elements of y outside the tolerance are rounding ties of the intermediate h.

    The kernel rounds h to bf16 from fp32 sums and the reference rounds it from fp64. A neuron
    whose exact h lies on the midpoint of two bf16 values, to within the error of the fp32 sums,
    can go to the other one. That moves the output row of its token by g * step(h_j) * W2[:, j],
    where step is the distance of the two bf16 values, and it can push a few elements of the row
    out of the tolerance.

    For every token with an element outside, the function looks for at most `max_flips` neurons
    within `window` steps of a tie such that, with exactly those rounded the other way in the
    reference, every element of the token is inside the unchanged tolerance of `tolerance`. It
    first adds, one at a time, the candidate that clears the most elements, taken from the 64
    nearest their tie. Where that does not clear the token it fits all candidates by least
    squares and rounds the coefficients to 0 or 1. A neuron is a candidate only if its flip moves
    some element by `min_effect` times the rms of y_ref or more.

    Returns a dict: `tokens` (tokens with an element outside), `flips` (neurons rounded the other
    way), `farthest` (the largest distance of a flipped neuron from its tie, in bf16 steps),
    `not_cleared` (tokens that no such set of flips brings inside), `y_ref` (the reference with
    the flips applied) and `explained`, which is True when every token is cleared and no flipped
    neuron is farther than `far` from its tie. The error of fp32 sums is orders below `far`. An
    error of the kernel is not a sum of at most four whole flips of neurons that sit on a tie.

    y_ref is `moe_ffn_reference(x, topk_ids, topk_weights, gate, up, down)` with its default
    `round_h=True`. A route with an expert id below 0 is skipped.
    """
    xd = x.double()
    yk = y.double().view_as(y_ref)
    rms = y_ref.pow(2).mean().sqrt()

    def outside(yt: Tensor, rt: Tensor) -> int:
        r = rt.float().to(torch.bfloat16).double()
        ulp = torch.pow(2.0, torch.floor(torch.log2(r.abs().clamp_min(1e-30))) - 7)
        return int(((yt - r).abs() > 2 * ulp + 1e-3 * rms).sum())

    ref_bf16 = y_ref.float().to(torch.bfloat16).double()
    ulp_y = torch.pow(2.0, torch.floor(torch.log2(ref_bf16.abs().clamp_min(1e-30))) - 7)
    tokens = torch.unique(((yk - ref_bf16).abs() > 2 * ulp_y + 1e-3 * rms).nonzero()[:, 0]).tolist()
    adjusted, flips, farthest, not_cleared = y_ref.clone(), 0, 0.0, 0
    for t in tokens:
        columns, distances = [], []
        for slot in range(topk_ids.shape[1]):
            e, g = int(topk_ids[t, slot]), float(topk_weights[t, slot])
            if e < 0:
                continue
            h = torch.nn.functional.silu(gate[e].double() @ xd[t]) * (up[e].double() @ xd[t])
            h_bf16 = h.float().to(torch.bfloat16).double()
            # the step between the two bf16 neighbors of the exact h; the tie is their midpoint
            mantissa, exponent = torch.frexp(h.abs().clamp_min(1e-300))
            step = torch.ldexp(torch.ones_like(mantissa), exponent - 8)
            position = mantissa * 256.0
            distance = ((position - torch.floor(position)) - 0.5).abs()
            reach = g * step * down[e].abs().amax(dim=0).double()  # the largest move of an element by this flip
            j = ((distance < window) & (h != h_bf16) & (reach >= min_effect * rms)).nonzero()[:, 0]
            columns.append(down[e][:, j].double() * (g * torch.sign(h - h_bf16)[j] * step[j])[None, :])
            distances.append(distance[j])
        pick = None
        if columns and sum(c.shape[1] for c in columns):
            A, dist = torch.cat(columns, dim=1), torch.cat(distances)
            f = torch.zeros(A.shape[1], dtype=A.dtype, device=A.device)
            nearest = torch.argsort(dist).tolist()[:64]
            for _ in range(max_flips):
                now = outside(yk[t], y_ref[t] + A @ f)
                if now == 0:
                    break
                best, best_i = now, None
                for i in nearest:  # nearest the tie first: among equals the nearest wins
                    if f[i]:
                        continue
                    f[i] = 1
                    n = outside(yk[t], y_ref[t] + A @ f)
                    f[i] = 0
                    if n < best:
                        best, best_i = n, i
                if best_i is None:
                    break
                f[best_i] = 1
            if outside(yk[t], y_ref[t] + A @ f) == 0:
                pick = f
            else:
                c = torch.linalg.lstsq(A, (yk[t] - y_ref[t])[:, None]).solution[:, 0]
                f = torch.round(c).clamp(0, 1)
                if int(f.sum()) <= max_flips and outside(yk[t], y_ref[t] + A @ f) == 0:
                    pick = f
        if pick is None:
            not_cleared += 1
            continue
        adjusted[t] = y_ref[t] + A @ pick
        flips += int(pick.sum())
        if int(pick.sum()):
            farthest = max(farthest, float(dist[pick.bool()].max()))
    return {
        "tokens": len(tokens),
        "flips": flips,
        "farthest": farthest,
        "not_cleared": not_cleared,
        "explained": not_cleared == 0 and farthest <= far,
        "y_ref": adjusted,
    }
