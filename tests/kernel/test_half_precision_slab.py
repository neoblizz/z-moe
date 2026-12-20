"""Tests of ZMoeConfig.slab_q15, the half-size partial outputs.  The field is off by default and part of `fast`.

The epilogue rounds the fp32 accumulators of two adjacent 16-column blocks to 8 half-precision values in one 16 B
store, and a reducer lane widens one 16 B load for two output quads and sums in fp32.  A call in which a sum is
not finite is computed again with fp32 partial outputs (ZMoe.finish).

    python -m pytest tests/kernel/test_half_precision_slab.py
"""

import copy
import dataclasses

import pytest
import torch

from support import inputs
from zmoe.kernel import op as ZO
from zmoe.kernel import zmoe as Z
from test_decode_plans import both, nan_y
from test_any_grid import GS, routed, soak, verify
from test_mxfp4_weights import make_op

pytestmark = pytest.mark.gpu

inputs.SHAPES.setdefault("cut_small", (16, 4, 256, 512))  # E, K, H, I: 8 units per tile
inputs.SHAPES.setdefault("dec_k8", (64, 8, 256, 512))
inputs.SHAPES.setdefault("ks_1536", (16, 4, 1536, 384))  # 6 units per tile
inputs.SHAPES.setdefault("w4_chunk", (8, 2, 256, 2048))


def test_off_by_default_and_layout():
    kw = dict(H=7168, I=2048, E=256, K=8, w_dtype="fp4")
    c = Z.ZMoeConfig(BM=64, **kw)
    assert not c.slab_q15 and c.slab_half is None and c.slab_bytes == 64 * 7168 * 4
    f = {x.name: x.default for x in dataclasses.fields(Z.ZMoeConfig)}
    assert f["slab_q15"] is False
    assert Z.ZMoeConfig(BM=64, slab_q15=True, **kw).slab_bytes == 64 * 7168 * 2 and Z.ZMoeConfig(BM=64, slab_q15=True, **kw).slab_half == "q15"
    for bm in (16, 32, 64, 128):  # pairs of column blocks: an even number per wavefront and pass, for every block count
        c = Z.ZMoeConfig(BM=bm, slab_q15=True, **kw)
        assert all(c.nbd(n) % 2 == 0 for n in range(1, c.nm + 1))
    with pytest.raises(AssertionError):  # H = 64: one 16-column block per wavefront, no pair
        Z.ZMoeConfig(H=64, I=256, E=8, K=2, BM=16, w_dtype="bf16", slab_q15=True)
    assert Z.ZMoeConfig(H=64, I=256, E=8, K=2, BM=16, w_dtype="bf16").slab_half is None  # the default build takes it


KW = dict(q15=dict(slab_q15=True))


def check(op, inp, y):
    """The tolerance of the fp32 build, unchanged (tests/kernel/test_any_grid.py verify: 0 elements outside)."""
    return verify(op, inp, y)


def both_half(op, inp, g):
    """tests/kernel/test_decode_plans.py both(): direct plan and sorter plan, bit-equal when they cut alike."""
    return both(op, inp, g)


@pytest.fixture(scope="module", params=[(s_, f_) for s_ in ("cut_small", "dec_k8", "ks_1536") for f_ in ("q15",)], ids=lambda p: f"{p[0]}-{p[1]}")
def half(request):
    W = inputs.make_weights(request.param[0], "mxfp4", seed=1)
    return make_op(W, 16, **KW[request.param[1]]), W


@pytest.mark.parametrize("g", GS + [None])
@pytest.mark.parametrize("routing,M", [("uniform", 1), ("uniform", 2), ("uniform", 5), ("zipf", 16), ("one-expert", 7), ("uniform", 40), ("one-expert", 100), ("uniform", 200)])
def test_half_direct_and_sorter(half, routing, M, g):
    op, W = half
    for seed in (1, 2):
        both_half(op, routed(W, routing, M, seed), g)
    assert op.fallbacks == 0 and op.wide_fallbacks == 0 and op.retries == 0


@pytest.mark.parametrize("g", [1, 7, 64, 256, 257, 1000, None])
@pytest.mark.parametrize("routing,M", [("uniform", 300), ("zipf", 600), ("balanced", 1024)])
def test_half_sorter_plan(half, routing, M, g):
    op, W = half
    inp = routed(W, routing, M, 1)
    check(op, inp, op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H)))
    assert op.status() == 0 and op.wide_fallbacks == 0


@pytest.mark.parametrize("fmt", ["q15"])
@pytest.mark.parametrize("bm", [32, 64, 128])
@pytest.mark.parametrize("shape", ["cut_small", "w4_chunk"])
def test_half_tile_heights(shape, bm, fmt):
    """Tiles of 1 .. 8 real row blocks: every D specialization (blocks per pass 16 .. 2) and the packed stores."""
    W = inputs.make_weights(shape, "mxfp4", seed=2)
    op = make_op(W, bm, **KW[fmt])
    for routing, M in (("uniform", 1), ("uniform", 24), ("zipf", 100), ("uniform", 300), ("zipf", 700), ("one-expert", 150)):
        inp = routed(W, routing, M, 1)
        for g in (1, 7, 255, 256, 257, None):
            check(op, inp, op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H)))
    assert op.status() == 0 and op.wide_fallbacks == 0


@pytest.mark.parametrize("g", [1, 7, 256, 257])
def test_half_soak(half, g):
    """Alternating inputs back to back, unchecked: a slab slot left over from the other input would show; every repeat
    of an input gives the same bits."""
    op, W = half
    for M in (16, 300):
        A, B = routed(W, "uniform", M, 1), routed(W, "zipf", M, 2)
        soak(op, A, B, g)


@pytest.mark.parametrize("fmt,share,rel", [("q15", 20, 2.5e-4)])
def test_half_against_fp32(fmt, share, rel):
    """Next to the default build on the same launches: they differ in the last bf16 bit of a minority of the elements
    (every partial is rounded before the fp32 sum): fewer than 1 in `share`, by at most `rel` of the largest output."""
    W = inputs.make_weights("cut_small", "mxfp4", seed=1)
    hop, wide = make_op(W, 16, **KW[fmt]), make_op(W, 16)
    assert wide.cfg.slab_half is None
    for routing, M in (("uniform", 1), ("zipf", 16), ("uniform", 300), ("zipf", 700)):
        inp = routed(W, routing, M, 1)
        for g in (7, 256, 257, None):
            ya = hop(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H))
            yb = wide(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H))
            check(hop, inp, ya)
            verify(wide, inp, yb)
            ne = ya.view(torch.int16) != yb.view(torch.int16)
            assert int(ne.sum()) <= max(8, ya.numel() // share), int(ne.sum())
            assert (ya.float() - yb.float()).abs().max().item() <= max(rel, 2.0**-7) * yb.float().abs().max().item()


def strict(inp, y):
    """The tolerance of verify() without its cosine (torch clamps the norms at 1e-8: meaningless for tiny outputs)."""
    m = inputs.compare(y, inp.reference())
    assert not m["nan"] and m["n_bad"] == 0 and m["rel_rms"] < 1.8e-3, m


def scaled(inp, s):
    out = copy.copy(inp)
    out.x = (inp.x.float() * s).to(torch.bfloat16).contiguous()
    out._ref = {}
    return out


@pytest.mark.parametrize("scale", [400.0, 1e-3, 3e-5, 1e-12, 1e9])
def test_q15_has_no_range_window(scale):
    """The block's exponent is fp32's: the same tolerance at any magnitude, and no recomputation."""
    W = inputs.make_weights("cut_small", "mxfp4", seed=1)
    op = make_op(W, 16, slab_q15=True)
    for routing, M in (("uniform", 1), ("zipf", 16), ("uniform", 300)):
        inp = scaled(routed(W, routing, M, 1), scale)
        for g in (7, 256, None):
            strict(inp, op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H)))
    assert op.wide_fallbacks == 0 and op.status() == 0


@pytest.mark.parametrize("fmt", ["q15"])
def test_half_nonfinite_input_gives_the_fp32_builds_result(fmt):
    """An infinity in x: the result is not finite in the fp32 build either; the half-precision builds return the fp32
    build's bits (recomputed), never a finite number in place of an infinity or a NaN."""
    W = inputs.make_weights("cut_small", "mxfp4", seed=1)
    hop, wide = make_op(W, 16, **KW[fmt]), make_op(W, 16)
    inp = scaled(routed(W, "uniform", 300, 1), 1.0)
    inp.x[7, 5] = float("inf")
    ya = hop(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(300, W.H))
    yb = wide(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(300, W.H))
    assert hop.wide_fallbacks == 1 and hop.status() == 0
    assert not torch.isfinite(yb.float()).all() and torch.equal(ya.view(torch.int16), yb.view(torch.int16))


def nonfinite(inp, row):
    """A copy of inp with an infinity in x[row].  The output of that token is then not finite with fp32 partial
    outputs either, so a q15 build computes the call again (ZMoe.finish)."""
    out = scaled(inp, 1.0)
    out.x[row, 5] = float("inf")
    return out


def test_nonfinite_input_is_recomputed_in_fp32():
    """Every call with an infinity in x is computed again, once: the direct plans (M 1 and 16) and the sorter plan
    (M 300), at three grids.  The result has the bits of the fp32 build."""
    W = inputs.make_weights("cut_small", "mxfp4", seed=1)
    hop, wide = make_op(W, 16, slab_q15=True), make_op(W, 16)
    n = 0
    for routing, M in (("uniform", 1), ("zipf", 16), ("uniform", 300)):
        inp = nonfinite(routed(W, routing, M, 1), min(7, M - 1))
        assert bool(hop.cfg.direct_ok(M)) == (M <= 16)
        for g in (7, 256, None):
            ya = hop(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H))
            n += 1
            assert hop.wide_fallbacks == n and hop.status() == 0, (routing, M, g)
            yb = wide(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H))
            assert not torch.isfinite(yb.float()).all(), (routing, M, g)
            assert torch.equal(ya.view(torch.int16), yb.view(torch.int16)), (routing, M, g)  # the fp32 build's bits
    # finite again: no recomputation, and the op is not stuck in the fp32 build
    inp = routed(W, "uniform", 300, 1)
    check(hop, inp, hop(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(300, W.H)))
    assert hop.wide_fallbacks == n


def test_nonfinite_input_under_an_expert_mask():
    """The recomputation keeps the call's expert mask."""
    W = inputs.make_weights("cut_small", "mxfp4", seed=1)
    hop, wide = make_op(W, 16, slab_q15=True), make_op(W, 16)
    mask = torch.ones(W.E, dtype=torch.int32, device="cuda")
    mask[::3] = 0
    inp = routed(W, "uniform", 300, 1)
    row = int((mask[inp.topk_ids.long()] != 0).any(1).nonzero()[0])  # a token that keeps a route under the mask
    inp = nonfinite(inp, row)
    ya = hop(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(300, W.H), expert_mask=mask)
    yb = wide(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(300, W.H), expert_mask=mask)
    assert hop.wide_fallbacks == 1 and hop.status() == 0
    assert not torch.isfinite(yb[row].float()).all() and torch.equal(ya.view(torch.int16), yb.view(torch.int16))
    # The mask changes the result, so the equal bits above show that the recomputation had it.
    yn = wide(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(300, W.H))
    assert not torch.equal(yb.view(torch.int16), yn.view(torch.int16))


def test_nonfinite_input_unchecked_raises():
    """Behind several unchecked launches finish() cannot tell which y to compute again, and it raises.  Behind one
    unchecked launch it computes that call again."""
    W = inputs.make_weights("cut_small", "mxfp4", seed=1)
    hop, wide = make_op(W, 16, slab_q15=True), make_op(W, 16)
    inp = nonfinite(routed(W, "uniform", 300, 1), 7)
    for _ in range(3):
        hop(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(300, W.H), check=False)
    with pytest.raises(RuntimeError, match="half-precision slab"):
        hop.finish()
    hop.flags[0] = 0
    ok = routed(W, "uniform", 300, 1)
    check(hop, ok, hop(ok.x, ok.topk_ids, ok.topk_w, y=nan_y(300, W.H)))  # usable afterwards
    # ONE unchecked launch is repaired by finish()
    y = hop(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(300, W.H), check=False)
    hop.finish()
    yb = wide(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(300, W.H))
    assert hop.wide_fallbacks == 1 and hop.status() == 0 and torch.equal(y.view(torch.int16), yb.view(torch.int16))


def test_fp32_recompute_build_takes_the_callers_allocator():
    """alloc=: the fp32 build that computes such a call again keeps its work buffers in an arena from the caller's
    allocator too, and not in allocations of torch."""
    W = inputs.make_weights("cut_small", "mxfp4", seed=1)
    got = []

    def alloc(n):
        got.append(torch.empty(n + 4096, dtype=torch.uint8, device="cuda")[:n])
        return got[-1]

    hop = Z.ZMoe(Z.ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=16, w_dtype="fp4", slab_q15=True), packed=inputs.preshuffle_mxfp4(W), alloc=alloc)
    wide = make_op(W, 16)
    inp = nonfinite(routed(W, "uniform", 300, 1), 7)
    ya = hop(inp.x, inp.topk_ids, inp.topk_w, g=256, y=nan_y(300, W.H))
    yb = wide(inp.x, inp.topk_ids, inp.topk_w, g=256, y=nan_y(300, W.H))
    assert hop.wide_fallbacks == 1 and hop.status() == 0 and torch.equal(ya.view(torch.int16), yb.view(torch.int16))
    w = hop._wide
    assert len(got) == 2 and any(w.arena is a for a in got) and any(hop.arena is a for a in got)
    lo, hi = w.arena.data_ptr(), w.arena.data_ptr() + w.arena.numel()
    assert all(lo <= t.data_ptr() and t.data_ptr() + t.numel() * t.element_size() <= hi for t in (w.ws, w.hs, w.flags, w.ps, w.sorted_ids, w.rmeta))


@pytest.fixture(scope="module")
def dsv3_w():
    W = inputs.make_weights("dsv3", "mxfp4", False, 0)
    return W, inputs.preshuffle_mxfp4(W)


@pytest.fixture(scope="module", params=["q15"])
def dsv3(request, dsv3_w):
    W, pk = dsv3_w
    kw = dict(H=W.H, I=W.I, E=W.E, K=W.K, w_dtype="fp4", packed=pk)
    return ZO.ZMoeOp(**kw, **KW[request.param]), ZO.ZMoeOp(**kw), W


@pytest.mark.parametrize("M,routing,seed", [(1, "replay:decode", 3), (16, "uniform", 4), (64, "replay:decode", 3), (256, "uniform", 0), (257, "zipf", 3), (700, "zipf", 3),
                                            (1024, "replay:prefill", 3), (2048, "replay:prefill", 4)])
def test_dsv3_half(dsv3, M, routing, seed):
    """DeepSeek-V3, the op's own tile height, next to the fp32 build on the same launch.  On this shape the fp32 build
    has a few elements outside the tolerance from M = 256 (1 - 40 at M 256 - 512, up to 301 of 29.4 M at M 4096).
    q15: at most 4 more than the fp32 build (measured: 0 - 2 more), and rel-rms < 1.8e-3."""
    op, wide, W = dsv3
    inp = inputs.make_inputs(M, routing, W, seed)
    ref = inp.reference()
    for g in (1, 7, 255, 256, 257, None) if M <= 700 else (256, 257, None):
        m = inputs.compare(op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H)), ref)
        m32 = inputs.compare(wide(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H)), ref)
        lim = m32["n_bad"] + 4
        assert not m["nan"] and m["cos"] > 0.99999 and m["rel_rms"] < 1.8e-3 and m["n_bad"] <= lim, (M, g, m, m32)
    assert op.status() == 0 and op.wide_fallbacks == 0 and op.retries == 0


def test_op_uses_the_packed_slab_only_where_the_reducers_stream(dsv3_w):
    """ZMoeOp.packs: M H > 512 CUS.  Below it a call runs the fp32-slab build: the default op's bits."""
    W, pk = dsv3_w
    kw = dict(H=W.H, I=W.I, E=W.E, K=W.K, w_dtype="fp4", packed=pk)
    op, plain = ZO.ZMoeOp(**kw, slab_q15=True), ZO.ZMoeOp(**kw)
    assert op.packed_slab and not plain.packed_slab
    assert [op.packs(M) for M in (1, 4, 16, 18, 19, 64, 4096)] == [False, False, False, False, True, True, True]
    assert not any(plain.packs(M) for M in (1, 64, 4096))
    for M, routing in ((1, "replay:decode"), (16, "uniform"), (18, "uniform")):
        inp = inputs.make_inputs(M, routing, W, 1)
        ya, yb = op(inp.x, inp.topk_ids, inp.topk_w), plain(inp.x, inp.topk_ids, inp.topk_w)
        assert torch.equal(ya.view(torch.int16), yb.view(torch.int16)) and op._last.cfg.slab_half is None
        assert op.build_for(M) is op._last
    inp = inputs.make_inputs(19, "uniform", W, 1)
    y = op(inp.x, inp.topk_ids, inp.topk_w)
    assert op._last.cfg.slab_half == "q15" and op.build_for(19) is op._last and op.build(16) is op._last
    m = inputs.compare(y, inp.reference())
    assert not m["nan"] and m["n_bad"] == 0, m
    assert set(op._ops) == {16, (16, "fp32")} and len({id(b.w1) for b in op._ops.values()}) == 1
    assert plain.build_for(1) is plain.build(16) and set(plain._ops) == {16}
    assert op.status() == 0 and op.wide_fallbacks == 0
