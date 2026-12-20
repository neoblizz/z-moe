"""This example runs one small call at several grid sizes and prints the plan and the error at each.

The call has 48 tokens, and each token takes 4 of 32 experts.  The layer has H 256 and I 1024.  The call runs
at seven grids and, in the last row, at the grid the kernel chooses when you pass none.  The 32 tiles of the
call are 512 units of 64 neurons.  A grid of g workgroups cuts them into g ranges of near-equal length (73 or
74 units at grid 7), and the output stays inside the tolerance of zmoe.reference at every grid.  The grid size
changes the number of seams.  A seam is a cut inside a tile, and each one is one more slab (the private
partial output of a piece) for the reducers to read back.  Grid 2 cuts at a tile boundary and has no seam, and
grid 7 has 6.  Grid 255 has 239, because 512 / 255 puts nearly every cut inside a tile.  Called without a
grid, the kernel launches 256 workgroups and its grid rule cuts every tile into 8 equal slices, which for this
call is the cut of grid 256.

On an MI355X with the kernel installed the call runs on the kernel.  Elsewhere it runs on zmoe.sketch, which
is the same algorithm in plain torch.  The first line of the output says which of the two ran.

    python examples/03_grid_size.py

Expected output on a machine without the kernel is shown below.  The largest error is the largest
|y - bf16(reference)| of the call.  Here it is one bf16 step of an element near 0.006.  Which elements
differ in their last bit depends on the CPU, because torch adds the terms of a dot product in an order that
depends on the machine, so this column can read another value elsewhere.  The other columns do not change.
On the kernel the last column can be above 0, because the kernel accumulates the gate and up products in fp32,
and an h on a rounding tie then moves a few elements of its token.  The docstring of zmoe/sketch.py has the
details, and zmoe.reference.explain_ties tests for it.

    backend: the sketch (zmoe.sketch, plain torch on the CPU)
    call: 48 tokens, 4 of 32 experts each: 32 tiles of 16 rows, 512 units
    grid   ranks  cut         seams  slabs  largest error  outside tolerance
       1       1  equal-unit      0     32       3.05e-05  0 of 12288
       2       2  equal-unit      0     32       3.05e-05  0 of 12288
       7       7  equal-unit      6     38       3.05e-05  0 of 12288
      64      64  equal-unit     32     64       3.05e-05  0 of 12288
     255     255  equal-unit    239    271       3.05e-05  0 of 12288
     256     256  equal-unit    224    256       3.05e-05  0 of 12288
     257     257  equal-unit    240    272       3.05e-05  0 of 12288
    None     256  aligned       224    256       3.05e-05  0 of 12288

The output on an MI355X with the kernel is shown below, as system B printed it on day 9.  The plan is the
same, because the plan is arithmetic on the routing.  The largest error is one bf16 step of an element between
0.25 and 0.5, which the tolerance allows, and it is the same at every grid although another grid sums in
another order.

    backend: the kernel on AMD Instinct MI355X
    call: 48 tokens, 4 of 32 experts each: 32 tiles of 16 rows, 512 units
    grid   ranks  cut         seams  slabs  largest error  outside tolerance
       1       1  equal-unit      0     32       1.95e-03  0 of 12288
       2       2  equal-unit      0     32       1.95e-03  0 of 12288
       7       7  equal-unit      6     38       1.95e-03  0 of 12288
      64      64  equal-unit     32     64       1.95e-03  0 of 12288
     255     255  equal-unit    239    271       1.95e-03  0 of 12288
     256     256  equal-unit    224    256       1.95e-03  0 of 12288
     257     257  equal-unit    240    272       1.95e-03  0 of 12288
    None     256  aligned       224    256       1.95e-03  0 of 12288
"""

import torch

from zmoe import MoEFFN, kernel_available, moe_ffn_reference, tolerance
from zmoe.plan import plan_topk
from zmoe.sketch import moe_ffn_sketch

E, K, H, I, M = 32, 4, 256, 1024, 48  # noqa: E741
GRIDS = (1, 2, 7, 64, 255, 256, 257, None)


def small_call(seed=0):
    """x, topk_ids, topk_weights and the bf16 weights of one layer, from a seeded generator."""
    rng = torch.Generator().manual_seed(seed)
    x = torch.randn(M, H, generator=rng).to(torch.bfloat16)
    gate = (torch.randn(E, I, H, generator=rng) / H**0.5).to(torch.bfloat16)
    up = (torch.randn(E, I, H, generator=rng) / H**0.5).to(torch.bfloat16)
    down = (torch.randn(E, H, I, generator=rng) / I**0.5).to(torch.bfloat16)
    ids = torch.stack([torch.randperm(E, generator=rng)[:K] for _ in range(M)])
    weights = torch.softmax(torch.randn(M, K, generator=rng), dim=1)
    return x, ids, weights, gate, up, down


def kernel_layer(gate, up, down):
    """The layer on the kernel where this machine can run it, else None."""
    if not kernel_available()[0]:
        return None
    return MoEFFN.from_weights(gate.cuda(), up.cuda(), down.cuda(), top_k=K, backend="kernel")


def main():
    x, ids, weights, gate, up, down = small_call()
    y_ref = moe_ffn_reference(x, ids, weights, gate, up, down)
    layer = kernel_layer(gate, up, down)
    if layer is None:
        print("backend: the sketch (zmoe.sketch, plain torch on the CPU)")
    else:
        print(f"backend: the kernel on {torch.cuda.get_device_name()}")
    p = plan_topk(ids, E, 1, I=I, H=H)
    print(f"call: {M} tokens, {K} of {E} experts each: {len(p.tiles)} tiles of {p.bm} rows, {p.T} units")
    print("grid   ranks  cut         seams  slabs  largest error  outside tolerance")
    for g in GRIDS:
        p = plan_topk(ids, E, g, I=I, H=H)  # the plan of the call at this grid, on either backend
        if layer is None:
            y, _ = moe_ffn_sketch(x, ids, weights, gate, up, down, g)
        else:
            y = layer(x.cuda(), ids.cuda(), weights.cuda(), grid=g).cpu()
        t = tolerance(y, y_ref)
        cut = f"{g!s:>4}  {p.workers:6}  {p.kind:10}  {p.seams:5}  {p.slabs:5}"
        print(f"{cut}  {t['max_abs']:13.2e}  {t['n_bad']} of {y.numel()}")


if __name__ == "__main__":
    main()
