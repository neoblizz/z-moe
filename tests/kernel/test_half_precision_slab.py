"""Half-size partial outputs (ZMoeConfig.slab_q15, slab_f16, slab_bf16; all off by default, slab_q15 is part of `fast`).

The epilogue rounds the fp32 accumulators of two adjacent 16-column blocks to 8 half-precision values in one 16 B
store; a reducer lane widens one 16 B load for two output quads and sums in fp32.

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
    assert not c.slab_f16 and not c.slab_bf16 and not c.slab_q15 and c.slab_half is None and c.slab_bytes == 64 * 7168 * 4
    f = {x.name: x.default for x in dataclasses.fields(Z.ZMoeConfig)}
    assert f["slab_f16"] is False and f["slab_bf16"] is False and f["slab_q15"] is False
    assert Z.ZMoeConfig(BM=64, slab_q15=True, **kw).slab_bytes == 64 * 7168 * 2 and Z.ZMoeConfig(BM=64, slab_q15=True, **kw).slab_half == "q15"
    with pytest.raises(AssertionError):
        Z.ZMoeConfig(BM=64, slab_f16=True, slab_q15=True, **kw)
    assert Z.ZMoeConfig(BM=64, slab_f16=True, **kw).slab_bytes == 64 * 7168 * 2 and Z.ZMoeConfig(BM=64, slab_f16=True, **kw).slab_half == "f16"
    assert Z.ZMoeConfig(BM=128, slab_bf16=True, **kw).slab_half == "bf16"
    with pytest.raises(AssertionError):
        Z.ZMoeConfig(BM=64, slab_f16=True, slab_bf16=True, **kw)
    for bm in (16, 32, 64, 128):  # pairs of column blocks: an even number per wavefront and pass, for every block count
        c = Z.ZMoeConfig(BM=bm, slab_f16=True, **kw)
        assert all(c.nbd(n) % 2 == 0 for n in range(1, c.nm + 1))
    with pytest.raises(AssertionError):  # H = 64: one 16-column block per wavefront, no pair
        Z.ZMoeConfig(H=64, I=256, E=8, K=2, BM=16, w_dtype="bf16", slab_f16=True)
    assert Z.ZMoeConfig(H=64, I=256, E=8, K=2, BM=16, w_dtype="bf16").slab_half is None  # the default build takes it


KW = dict(f16=dict(slab_f16=True), q15=dict(slab_q15=True), bf16=dict(slab_bf16=True))


def check(op, inp, y):
    """q15: the tolerance of the fp32 build, unchanged (tests/kernel/test_any_grid.py verify: 0 elements outside).
    f16: its measured contract: rel-rms as the fp32 build's within 2 %, and at most 1 element in 10 000
    outside the tolerance (measured: 0 - 3 of up to 51 200 on these shapes, where the fp32 build has 0)."""
    if op.cfg.slab_half == "q15":
        return verify(op, inp, y)
    m = inputs.compare(y, inp.reference())
    assert not m["nan"] and m["cos"] > 0.99999 and m["rel_rms"] < 1.8e-3 and m["n_bad"] <= max(3, y.numel() // 10000), m


def both_half(op, inp, g):
    """tests/kernel/test_decode_plans.py both(), with this file's check: direct plan and sorter plan, bit-equal when they cut alike."""
    if op.cfg.slab_half == "q15":
        return both(op, inp, g)
    yd = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(inp.M, op.cfg.H), direct=True)
    ys = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(inp.M, op.cfg.H), direct=False)
    check(op, inp, yd)
    check(op, inp, ys)
    assert op.cfg.nm > 1 or torch.equal(yd.view(torch.int16), ys.view(torch.int16)), "direct plan and sorter plan differ"
    assert op.status() == 0


@pytest.fixture(scope="module", params=[(s_, f_) for s_ in ("cut_small", "dec_k8", "ks_1536") for f_ in ("q15", "f16")], ids=lambda p: f"{p[0]}-{p[1]}")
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


@pytest.mark.parametrize("fmt", ["q15", "f16"])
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
        if op.cfg.slab_half == "q15":
            soak(op, A, B, g)
            continue
        ys = [op((A, B)[i % 2].x, (A, B)[i % 2].topk_ids, (A, B)[i % 2].topk_w, g=g, y=nan_y(M, W.H), check=False) for i in range(8)]
        op.finish()
        for k, inp in enumerate((A, B)):
            check(op, inp, ys[k])
            assert all(torch.equal(y.view(torch.int16), ys[k].view(torch.int16)) for y in ys[k::2])


@pytest.mark.parametrize("fmt,share,rel", [("q15", 20, 2.5e-4), ("f16", 5, 2e-3)])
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


@pytest.mark.parametrize("scale,why", [(400.0, "partials above 65504"), (1e-3, "outputs below 2^-10"), (3e-5, "outputs far below the smallest normal f16")])
def test_f16_out_of_range_is_recomputed_in_fp32(scale, why):
    W = inputs.make_weights("cut_small", "mxfp4", seed=1)
    half, wide = make_op(W, 16, slab_f16=True), make_op(W, 16)
    n = 0
    for routing, M in (("uniform", 1), ("zipf", 16), ("uniform", 300)):
        inp = scaled(routed(W, routing, M, 1), scale)
        for g in (7, 256, None):
            ya = half(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H))
            n += 1
            assert half.wide_fallbacks == n and half.status() == 0, why
            yb = wide(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H))
            assert torch.isfinite(ya.float()).all()
            assert torch.equal(ya.view(torch.int16), yb.view(torch.int16)), why  # the fp32 build's bits
            strict(inp, ya)
    # in range again: no fallback, and the op is not stuck in the wide build
    inp = routed(W, "uniform", 300, 1)
    check(half, inp, half(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(300, W.H)))
    assert half.wide_fallbacks == n


def test_f16_overflowing_partial_with_zero_weight():
    """A partial that overflows under a routing weight of 0: 0 * inf is a NaN in the fp32 sum, never a silent 0 or inf."""
    W = inputs.make_weights("cut_small", "mxfp4", seed=1)
    half = make_op(W, 16, slab_f16=True)
    inp = scaled(routed(W, "uniform", 16, 1), 400.0)
    tw = torch.zeros_like(inp.topk_w)
    y = half(inp.x, inp.topk_ids, tw, y=nan_y(16, W.H))
    assert half.wide_fallbacks == 1 and half.status() == 0
    assert (y.float() == 0).all()


def test_f16_out_of_range_unchecked_raises():
    W = inputs.make_weights("cut_small", "mxfp4", seed=1)
    half = make_op(W, 16, slab_f16=True)
    inp = scaled(routed(W, "uniform", 300, 1), 400.0)
    for _ in range(3):
        half(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(300, W.H), check=False)
    with pytest.raises(RuntimeError, match="half-precision slab"):
        half.finish()
    half.flags[0] = 0
    ok = routed(W, "uniform", 300, 1)
    check(half, ok, half(ok.x, ok.topk_ids, ok.topk_w, y=nan_y(300, W.H)))  # usable afterwards
    # ONE unchecked launch is repaired by finish()
    y = half(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(300, W.H), check=False)
    half.finish()
    assert half.wide_fallbacks == 1 and torch.isfinite(y.float()).all()


def test_f16_tokens_without_routes_are_not_out_of_range():
    """Tokens whose routes are all masked give y = 0 exactly; a share of y made of such rows is not "below the range"."""
    W = inputs.make_weights("cut_small", "mxfp4", seed=1)
    half = make_op(W, 16, slab_f16=True)
    inp = copy.copy(routed(W, "uniform", 300, 1))
    ids = inp.topk_ids.clone()
    ids[40:200] = torch.tensor([0, 3, 6, 9], dtype=torch.int32, device="cuda")
    mask = torch.ones(W.E, dtype=torch.int32, device="cuda")
    mask[::3] = 0
    y = half(inp.x, ids.contiguous(), inp.topk_w, y=nan_y(300, W.H), expert_mask=mask)
    assert half.wide_fallbacks == 0 and half.status() == 0 and (y[40:200].float() == 0).all() and (y[:40].float() != 0).any()


def test_f16_expert_mask_fallback():
    """The recomputation keeps the call's expert mask."""
    W = inputs.make_weights("cut_small", "mxfp4", seed=1)
    half, wide = make_op(W, 16, slab_f16=True), make_op(W, 16)
    inp = scaled(routed(W, "uniform", 300, 1), 400.0)
    mask = torch.ones(W.E, dtype=torch.int32, device="cuda")
    mask[::3] = 0
    ya = half(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(300, W.H), expert_mask=mask)
    yb = wide(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(300, W.H), expert_mask=mask)
    assert half.wide_fallbacks == 1 and torch.equal(ya.view(torch.int16), yb.view(torch.int16))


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


@pytest.mark.parametrize("fmt", ["q15", "bf16", "f16"])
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


@pytest.mark.parametrize("g", [1, 7, 256, 257, None])
def test_bf16_slab_contract(g):
    W = inputs.make_weights("cut_small", "mxfp4", seed=1)
    op = make_op(W, 16, slab_bf16=True)
    for routing, M in (("uniform", 1), ("zipf", 16), ("uniform", 300), ("zipf", 700)):
        inp = routed(W, routing, M, 1)
        y = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H))
        m = inputs.compare(y, inp.reference())
        assert not m["nan"] and m["cos"] > 0.99999 and m["rel_rms"] < 3e-3, m
        assert op.status() == 0 and op.wide_fallbacks == 0
    big = scaled(routed(W, "uniform", 300, 1), 400.0)  # no range limit
    m = inputs.compare(op(big.x, big.topk_ids, big.topk_w, g=g, y=nan_y(300, W.H)), big.reference())
    assert not m["nan"] and m["rel_rms"] < 3e-3 and op.wide_fallbacks == 0, m


@pytest.fixture(scope="module")
def dsv3_w():
    W = inputs.make_weights("dsv3", "mxfp4", False, 0)
    return W, inputs.preshuffle_mxfp4(W)


@pytest.fixture(scope="module", params=["q15", "f16"])
def dsv3(request, dsv3_w):
    W, pk = dsv3_w
    kw = dict(H=W.H, I=W.I, E=W.E, K=W.K, w_dtype="fp4", packed=pk)
    return ZO.ZMoeOp(**kw, **KW[request.param]), ZO.ZMoeOp(**kw), W


@pytest.mark.parametrize("M,routing,seed", [(1, "replay:decode", 3), (16, "uniform", 4), (64, "replay:decode", 3), (256, "uniform", 0), (257, "zipf", 3), (700, "zipf", 3),
                                            (1024, "replay:prefill", 3), (2048, "replay:prefill", 4)])
def test_dsv3_half(dsv3, M, routing, seed):
    """DeepSeek-V3, the op's own tile height, next to the fp32 build on the same launch.  On this shape the fp32 build
    has a few elements outside the tolerance from M = 256 (1 - 40 at M 256 - 512, up to 301 of 29.4 M at M 4096).
    q15: at most 4 more than the fp32 build (measured: 0 - 2 more).  f16: at most 1 element in 10 000 (measured:
    0 - 8 more than the fp32 build).  Both: rel-rms < 1.8e-3."""
    op, wide, W = dsv3
    q15 = "slab_q15" in op.kw
    inp = inputs.make_inputs(M, routing, W, seed)
    ref = inp.reference()
    for g in (1, 7, 255, 256, 257, None) if M <= 700 else (256, 257, None):
        m = inputs.compare(op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H)), ref)
        m32 = inputs.compare(wide(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H)), ref)
        lim = m32["n_bad"] + 4 if q15 else max(3, M * W.H // 10000)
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
