"""Tests of expert masks at decode sizes and of the seam constant of the grid rule.

(1) Direct plans are tested under an expert mask.  A shard of an expert-parallel layer holds a subset of the
experts and gets an expert mask.  The compute kernel plans by itself and drops the routes to disabled experts.
Every case of test_masked_direct runs the masked direct launch against the fp64 formula with the weights of the
masked routes set to 0, and compares it bit for bit with the sorter path under the same mask, for every g of the
suite (uniform routing at M 256 skips three of them).  The tests also cover an unmasked call after a masked one,
mask updates in place, and a token whose routes are all disabled (y = 0).
(2) The seam constant of the grid rule is 24 by default.  With ZMoeConfig(SEAM=None) it follows the tile's stream
time (24 x 2048 / I for I < 2048).  The tests check the device rule against its host mirror on shapes with
small I.

    python -m pytest tests/kernel/test_expert_mask.py
"""

import pytest
import torch

from support import inputs
from zmoe.kernel.zmoe import ZMoe, ZMoeConfig, mask_words
from test_any_grid import GS, routed
from test_mxfp4_weights import make_op

pytestmark = pytest.mark.gpu

DEV = "cuda"
inputs.SHAPES.setdefault("w4_small", (8, 2, 256, 512))
inputs.SHAPES.setdefault("dec_k8", (64, 8, 256, 512))
inputs.SHAPES.setdefault("mask_e256", (256, 8, 256, 128))  # all 8 mask words in use
inputs.SHAPES.setdefault("mask_e320", (320, 4, 256, 128))  # more than 256 experts: route plan only, 10 mask words


def nan_y(M, H):
    return torch.full((M, H), float("nan"), dtype=torch.bfloat16, device=DEV)


def bits(y):
    return y.view(torch.int16)


def masks_of(E, seed):
    g = torch.Generator().manual_seed(seed)
    out = {}
    m = torch.zeros(E, dtype=torch.int32)
    m[: max(1, E // 8)] = 1
    out["shard0"] = m  # expert-parallel: the first eighth
    m = torch.zeros(E, dtype=torch.int32)
    m[E - max(1, E // 8) :] = 1
    out["shard7"] = m
    out["random"] = (torch.rand(E, generator=g) < 0.5).to(torch.int32)
    out["all"] = torch.ones(E, dtype=torch.int32)
    out["one"] = torch.zeros(E, dtype=torch.int32)
    out["one"][(seed * 7) % E] = 1
    out["none"] = torch.zeros(E, dtype=torch.int32)
    return {k: v.to(DEV) for k, v in out.items()}


def check(op, inp, mask, g, name):
    W = inp.W
    assert op.cfg.direct_ok(inp.M)
    ref = inputs.reference(inp.x, inp.topk_ids, inp.topk_w * (mask[inp.topk_ids.long()] != 0).float(), W.W1, W.W2)
    f0 = op.fallbacks
    yd = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(inp.M, W.H), expert_mask=mask)
    assert op.fallbacks == f0, "the masked call left the direct plan"
    ys = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(inp.M, W.H), expert_mask=mask, direct=False)
    m = inputs.compare(yd, ref)
    assert not m["nan"] and m["n_bad"] == 0, (name, g, m)
    if m["rms_ref"] > 0:
        assert m["cos"] > 0.9999, (name, g, m)
    assert torch.equal(bits(yd), bits(ys)), f"masked direct plan and masked sorter plan differ ({name}, g = {g})"
    dead = (mask[inp.topk_ids.long()] == 0).all(1)
    if bool(dead.any()):
        assert float(yd[dead].float().abs().max()) == 0.0, "a token with every route disabled must give 0"
    assert op.status() == 0
    return yd


@pytest.fixture(scope="module", params=["w4_small", "dec_k8", "mask_e256"])
def small(request):
    W = inputs.make_weights(request.param, "mxfp4", seed=1)
    return make_op(W, 16), W


@pytest.mark.parametrize("g", GS)
@pytest.mark.parametrize("routing,M", [("uniform", 1), ("uniform", 5), ("uniform", 16), ("zipf", 16), ("uniform", 17), ("uniform", 64), ("zipf", 100), ("uniform", 256), ("one-expert", 7)])
def test_masked_direct(small, routing, M, g):
    op, W = small
    if routing == "uniform" and M == 256 and g in (3, 255, 1000):
        pytest.skip("covered by the neighboring grids")
    inp = routed(W, routing, M, 1)
    for name, mask in masks_of(W.E, M).items():
        check(op, inp, mask, g, name)


def test_mask_follows_tensor(small):
    """The mask bits are rewritten when the mask tensor or its version changes, and reset by an unmasked call."""
    op, W = small
    inp = routed(W, "uniform", 16, 2)
    ms = masks_of(W.E, 3)
    y_all = op(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(inp.M, W.H))
    y_m = check(op, inp, ms["random"], None, "random")
    y_again = op(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(inp.M, W.H))  # no mask: all experts again
    assert torch.equal(bits(y_all), bits(y_again))
    mask = ms["random"].clone()
    y1 = check(op, inp, mask, None, "clone")
    assert torch.equal(bits(y1), bits(y_m))
    mask.copy_(ms["shard0"])  # in place: same tensor, new version
    y2 = check(op, inp, mask, None, "in place")
    y3 = check(op, inp, ms["shard0"], None, "shard0")
    assert torch.equal(bits(y2), bits(y3))
    # the compute launch alone, with and without the mask
    y4 = nan_y(inp.M, W.H)
    op.compute(inp.x, y4, None, (inp.topk_ids, inp.topk_w), ms["shard0"])
    op.finish()
    assert torch.equal(bits(y4), bits(y3))
    op.compute(inp.x, y4, None, (inp.topk_ids, inp.topk_w))
    op.finish()
    assert torch.equal(bits(y4), bits(y_all))


def test_mask_unchecked_burst(small):
    """Back-to-back unchecked launches alternating two masks and no mask."""
    op, W = small
    inp = routed(W, "uniform", 16, 3)
    ms = masks_of(W.E, 5)
    want = {k: check(op, inp, ms[k], None, k).clone() for k in ("shard0", "random")}
    want[None] = op(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(inp.M, W.H)).clone()
    ys = []
    for i in range(18):
        k = ("shard0", None, "random")[i % 3]
        y = nan_y(inp.M, W.H)
        op(inp.x, inp.topk_ids, inp.topk_w, y=y, expert_mask=None if k is None else ms[k], check=False)
        ys.append((k, y))
    op.finish()
    for k, y in ys:
        assert torch.equal(bits(y), bits(want[k])), k


def test_mask_many_experts():
    """E > 256: the route plan only (M <= 16 at BM 16), 10 mask words."""
    W = inputs.make_weights("mask_e320", "mxfp4", seed=2)
    op = make_op(W, 16)
    assert mask_words(W.E) == 10 and op.cfg.direct_ok(16) == 1 and op.cfg.direct_ok(17) == 0
    for M in (1, 9, 16):
        inp = inputs.make_inputs(M, "uniform", weights=W, seed=M)
        for name, mask in masks_of(W.E, M).items():
            for g in (1, 7, 256, None):
                check(op, inp, mask, g, name)


def test_mask_fallback():
    """Duplicate ids of an ENABLED expert (more than BM rows): status 2 -> the sorter path, with the mask."""
    from test_any_grid import with_routing

    W = inputs.make_weights("w4_small", "mxfp4", seed=1)
    op = make_op(W, 16)
    inp = with_routing(W, 16, [[3, 3]] * 12 + [[1, 2]] * 4, seed=3, name="dup")
    mask = torch.ones(W.E, dtype=torch.int32, device=DEV)
    mask[1] = 0
    y = op(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(16, W.H), expert_mask=mask)
    assert op.fallbacks == 1
    ys = op(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(16, W.H), expert_mask=mask, direct=False)
    assert torch.equal(bits(y), bits(ys))


def test_dsv3_shard():
    """DeepSeek-V3 expert-parallel shard (32 of 256 experts), real decode routing: direct = sorter path = reference."""
    W = inputs.make_weights("dsv3", "mxfp4", seed=0)
    packed = inputs.preshuffle_mxfp4(W)
    nl = W.E // 8
    for bm in (16, 32):
        op = ZMoe(ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=bm, w_dtype="fp4"), packed=packed)
        for M, p in ((16, 7), (64, 1), (256, 3)):
            inp = inputs.make_inputs(M, "replay:decode", weights=W, seed=M)
            ids = (inp.topk_ids - p * nl) % W.E
            keep = (ids < nl).any(1)
            x, ids, tw = inp.x[keep].contiguous(), ids[keep].contiguous().to(torch.int32), inp.topk_w[keep].contiguous()
            mask = torch.zeros(W.E, dtype=torch.int32, device=DEV)
            mask[:nl] = 1
            ref = inputs.reference(x, ids, tw * mask[ids.long()].float(), W.W1, W.W2)
            assert op.cfg.direct_ok(x.shape[0])
            for g in (None, 256, 7):
                yd = op(x, ids, tw, g=g, y=nan_y(x.shape[0], W.H), expert_mask=mask)
                m = inputs.compare(yd, ref)
                assert not m["nan"] and m["n_bad"] == 0 and m["cos"] > 0.9999, (bm, M, g, m)
                if bm == 16:
                    ys = op(x, ids, tw, g=g, y=nan_y(x.shape[0], W.H), expert_mask=mask, direct=False)
                    assert torch.equal(bits(yd), bits(ys)), (bm, M, g)
            assert op.fallbacks == 0 and op.retries == 0


# ------------------------------------------------------------------------------------------- grid rule, small I
def test_seam_constant():
    from zmoe.kernel.zmoe import grid_rule, grid_slices

    c = lambda I, **kw: ZMoeConfig(H=7168, I=I, E=256, K=8, w_dtype="fp4", **kw)  # noqa: E731, E741
    n = lambda I: c(I, SEAM=None).SEAM  # noqa: E731, E741   the I-scaled constant is opt-in (SEAM=None); the default stays 24
    assert n(2048) == 24 and n(3072) == 24 and n(256) == 192 and n(1536) == 32 and c(256).SEAM == 24 and c(1536).SEAM == 24
    assert c(2048) == c(2048, SEAM=None)
    for tiles in range(129, 154):  # the band the constant decides at one slice per tile
        assert grid_slices(tiles, 4, 256, 256, 192) == 1 and grid_rule(tiles, 4, 256, 256, 192) == tiles
    assert grid_slices(140, 4, 256, 256, 24) == 0 and grid_slices(140, 32, 256, 256, 24) == 0  # DeepSeek-V3: unchanged
    assert grid_slices(160, 32, 256, 256, 24) == 1


def test_grid_rule_small_i():
    """I = 128, 129 .. 153 tiles: the kernel takes one workgroup per tile (timestamps of a ktime build), as its host
    mirror says; with the DeepSeek-V3 constant it takes the equal-unit cut over all 256."""
    from zmoe.kernel import ktime
    from zmoe.kernel.zmoe import grid_rule
    from test_decode_plans import both

    W = inputs.make_weights("mask_e256", "mxfp4", seed=1)
    packed = inputs.preshuffle_mxfp4(W)
    kw = dict(H=W.H, I=W.I, E=W.E, K=W.K, BM=16, w_dtype="fp4")
    op = ZMoe(ZMoeConfig(SEAM=None, **kw), packed=packed)
    assert op.cfg.SEAM == 24 * 2048 // W.I and ZMoeConfig(**kw).SEAM == 24
    seen = 0
    for seed in range(1, 8):
        inp = inputs.make_inputs(24, "uniform", weights=W, seed=seed)
        tiles = int((inp.counts > 0).sum())
        if not 129 <= tiles <= 153:
            continue
        seen += 1
        both(op, inp, None)
        for seam, want in ((None, tiles), (24, min(256, tiles * op.cfg.U))):
            opk = ZMoe(ZMoeConfig(ktime=True, SEAM=seam, **kw), share=op)
            assert grid_rule(tiles, opk.cfg.U, 256, 256, opk.cfg.SEAM) == want
            y = nan_y(inp.M, W.H)
            opk._buffers(inp.M, 256)
            opk.compute(inp.x, y, None, (inp.topk_ids, inp.topk_w))
            opk.finish()
            n = opk.kt.decode()["ns"][:256]
            assert int((~torch.isnan(torch.as_tensor(n[:, ktime.T_AUX2]))).sum()) == want, (seed, seam, tiles)
            m = inputs.compare(y, inp.reference())
            assert not m["nan"] and m["n_bad"] == 0, (seed, seam, m)
        if seen == 2:
            break
    assert seen >= 1
