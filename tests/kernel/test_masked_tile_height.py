"""Tests of the tile height of masked calls (zmoe/kernel/op.py).

Under a mask the op takes the tile height from the expected rows of the shard, in closed form from (M, K, E, nl)
with no routing read.  Unmasked calls keep their rule.  The tests cover the closed forms on the host and run the
op under masks of 1/8, 1/4 and 1/2 of the experts, an empty mask and a full mask.  In these calls the height that
the op runs is the rule's, and the result matches the masked fp64 reference and equals the build of that height
called directly, for every g of the suite.  The tests also check that the enabled count follows the mask tensor,
and they run DeepSeek-V3 shards on replayed prefill routing.

    python -m pytest tests/kernel/test_masked_tile_height.py
"""

import math

import pytest
import torch

from support import inputs
from zmoe.kernel import op as ZO

pytestmark = pytest.mark.gpu

DEV = "cuda"
GS = [1, 2, 7, 64, 255, 256, 257]
inputs.SHAPES.setdefault("mask_e256", (256, 8, 256, 128))  # E, K, H, I


def nan_y(M, H):
    return torch.full((M, H), float("nan"), dtype=torch.bfloat16, device=DEV)


def bits(y):
    return y.view(torch.int16)


# ------------------------------------------------------------------------------------------------ closed forms
def test_routes_here_closed_form():
    for K, E in ((8, 256), (4, 16), (2, 8), (8, 128), (9, 257)):
        for nl in range(1, E):
            want = K * nl / E / (1 - math.comb(E - nl, K) / math.comb(E, K))
            got = ZO.routes_here(K, E, nl)
            assert abs(got - want) < 1e-9 * want, (K, E, nl)
            assert 1.0 <= got <= K + 1e-9  # a routed token has at least one route here, at most K
            assert ZO.routes_here(K, E, nl, "all") == K * nl / E
        assert ZO.routes_here(K, E, 0) == 0.0 and ZO.routes_here(K, E, E) == K and ZO.routes_here(K, E, E, "all") == K
    # DeepSeek-V3: 8 / 4 / 2 expert-parallel shards
    assert [round(ZO.routes_here(8, 256, n), 3) for n in (32, 64, 128)] == [1.511, 2.213, 4.014]


def test_masked_height_closed_form():
    h = ZO.masked_tile_height
    # DeepSeek-V3 DEP8 (32 experts here, 1.51 rows per token here): 16 up to 1024 expected rows, 32 up to 4096, 64 up to 16384
    assert [h(M, 8, 256, 32) for M in (1, 13, 100, 386, 677, 678, 715, 1482, 2710, 2711, 2896, 5902, 10843, 10844, 1 << 20)] == [16, 16, 16, 16, 16, 32, 32, 32, 32, 64, 64, 64, 64, 128, 128]
    assert [h(M, 8, 256, 64) for M in (245, 462, 463, 1002, 1850, 1851, 1991, 7967)] == [16, 16, 32, 32, 32, 64, 64, 128]  # DEP4
    assert [h(M, 8, 256, 128) for M in (128, 255, 256, 1020, 1021, 4081, 4082)] == [16, 16, 32, 32, 64, 64, 128]  # DEP2
    assert [h(M, 8, 256, 32, tokens="all") for M in (1024, 1025, 4096, 4097)] == [16, 32, 32, 64]  # every token passed: 1 row per token
    assert h(1 << 20, 8, 256, 32, top=64) == 64 and h(5000, 8, 256, 0) == 16
    for M in range(1, 40000, 97):
        for K, E, nl in ((8, 256, 32), (8, 256, 255), (4, 16, 2), (8, 128, 16), (2, 8, 1)):
            for tk in ("routed", "all"):
                b, rows = h(M, K, E, nl, tokens=tk), M * ZO.routes_here(K, E, nl, tk)
                assert b in (16, 32, 64, 128) and (b == 128 or 4 * b * b >= rows) and (b == 16 or b * b < rows)


def test_unmasked_rule_unchanged():
    """No mask, or a mask that enables more than half of the experts: the unmasked rule (frozen values of
    tests/kernel/test_op.py)."""
    for E, K, top, wd in ((256, 8, 128, "fp4"), (128, 8, 128, "fp4"), (512, 8, 128, "fp4"), (256, 8, 64, "bf16")):
        op = ZO.ZMoeOp(H=256, I=128, E=E, K=K, w_dtype=wd)  # nothing is built before a call
        for M in list(range(1, 5000, 13)) + [256, 257, 512, 513, 1024, 1025, 2048, 4096, 1 << 20]:
            want = ZO.tile_height(M, K, E, top)
            assert op.tile_height(M) == want and op.tile_height(M, None) == want and op.tile_height(M, E) == want
            assert op.tile_height(M, E // 2 + 1) == want and op.tile_height(M, E - 1) == want  # more than half enabled: unmasked rule
            assert op.tile_height(M, E // 2) == ZO.masked_tile_height(M, K, E, E // 2, top)  # half or fewer: the shard rule
    op = ZO.ZMoeOp(H=7168, I=2048, E=256, K=8, w_dtype="fp4")
    assert [op.tile_height(M) for M in (1, 4, 16, 64, 256, 257, 512, 513, 1024, 1025, 2048, 4096)] == [16, 16, 16, 16, 16, 32, 32, 64, 64, 128, 128, 128]
    assert [op.tile_height(M, 32) for M in (715, 1482, 2896)] == [32, 32, 64]  # the same op under a DEP8 mask
    tp8 = ZO.ZMoeOp(H=7168, I=256, E=256, K=8, w_dtype="fp4")  # a TP8 shard is an unmasked call: unchanged
    assert [tp8.tile_height(M) for M in (1, 16, 64, 256, 1024, 4096)] == [16, 16, 16, 16, 64, 128]


# ------------------------------------------------------------------------------------------------ the op, small shape
@pytest.fixture(scope="module")
def small():
    W = inputs.make_weights("mask_e256", "mxfp4", seed=4)
    return ZO.ZMoeOp(H=W.H, I=W.I, E=W.E, K=W.K, w_dtype="fp4", packed=inputs.preshuffle_mxfp4(W)), W


def shard(W, M, routing, ngpu, p, seed, routed=True):
    """The tokens and the mask of shard p of ngpu: local experts first."""
    inp = inputs.make_inputs(M, routing, weights=W, seed=seed)
    nl = W.E // ngpu
    ids = (inp.topk_ids - p * nl) % W.E
    keep = (ids < nl).any(1) if routed else torch.ones(M, dtype=torch.bool, device=ids.device)
    x, ids, tw = inp.x[keep].contiguous(), ids[keep].contiguous().to(torch.int32), inp.topk_w[keep].contiguous()
    mask = torch.zeros(W.E, dtype=torch.int32, device=DEV)
    mask[:nl] = 1
    return x, ids, tw, mask, nl


def reference(W, x, ids, tw, mask):
    return inputs.reference(x, ids, tw * (mask[ids.long()] != 0).float(), W.W1, W.W2)


def close(y, ref, M):
    m = inputs.compare(y, ref)
    assert not m["nan"] and m["n_bad"] <= (0 if M <= 700 else 100), m
    if m["rms_ref"] > 0:
        assert m["cos"] > 0.99999, m


@pytest.mark.parametrize("routing", ["uniform", "zipf"])
@pytest.mark.parametrize("ngpu,M,bm", [(8, 16, 16), (8, 257, 16), (8, 900, 16), (8, 1300, 32), (8, 4400, 64), (4, 300, 16), (4, 700, 32), (4, 2200, 64), (2, 200, 16), (2, 300, 32), (2, 1100, 64), (2, 4200, 128)])
def test_op_masked_picks_and_is_correct(small, routing, ngpu, M, bm):
    op, W = small
    x, ids, tw, mask, nl = shard(W, M, routing, ngpu, ngpu - 1, seed=M + ngpu)
    Mh = x.shape[0]
    want = ZO.masked_tile_height(Mh, W.K, W.E, nl)
    if routing == "uniform":
        assert want == bm, (Mh, want)  # (zipf moves the token count of the shard: the height is the rule's on what it gets)
    assert op.tile_height(Mh, nl) == want and op.enabled(mask) == nl
    ref = reference(W, x, ids, tw, mask)
    for g in GS + [None]:
        y = op(x, ids, tw, g=g, y=nan_y(Mh, W.H), expert_mask=mask)
        assert op._last.cfg.BM == want and op.status() == 0
        close(y, ref, Mh)
        y1 = op.build(want)(x, ids, tw, g=g, y=nan_y(Mh, W.H), expert_mask=mask)  # the op adds nothing but the choice
        assert torch.equal(bits(y), bits(y1)), (g, want)
    dead = (mask[ids.long()] == 0).all(1)
    assert not bool(dead.any())
    assert op.retries == 0


@pytest.mark.parametrize("M", [5, 300, 700, 1100])
def test_full_and_empty_masks(small, M):
    """A mask that enables every expert is the unmasked call (same height, same bits); an empty mask gives y = 0 at
    height 16; a mask that passes all tokens (mask_tokens='all' callers) is correct whatever the height."""
    op, W = small
    inp = inputs.make_inputs(M, "uniform", weights=W, seed=M)
    full = torch.ones(W.E, dtype=torch.int32, device=DEV)
    none = torch.zeros(W.E, dtype=torch.int32, device=DEV)
    y0 = op(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(M, W.H))
    b0 = op._last.cfg.BM
    assert b0 == ZO.tile_height(M, W.K, W.E)
    y1 = op(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(M, W.H), expert_mask=full, direct=False)
    y0s = op(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(M, W.H), direct=False)
    assert op._last.cfg.BM == b0 and torch.equal(bits(y1), bits(y0s))
    close(y0, inp.reference(), M)
    close(y1, inp.reference(), M)
    y2 = op(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(M, W.H), expert_mask=none)
    assert op._last.cfg.BM == 16 and float(y2.float().abs().max()) == 0.0 and op.status() == 0
    # every token passed with a 1/8 mask (most have no route here): rows = M K / 8
    x, ids, tw, mask, nl = shard(W, M, "uniform", 8, 3, seed=M, routed=False)
    opa = ZO.ZMoeOp(H=W.H, I=W.I, E=W.E, K=W.K, w_dtype="fp4", packed=inputs.preshuffle_mxfp4(W), mask_tokens="all")
    assert opa.tile_height(M, nl) == ZO.masked_tile_height(M, W.K, W.E, nl, tokens="all")
    ya = opa(x, ids, tw, y=nan_y(M, W.H), expert_mask=mask)
    close(ya, reference(W, x, ids, tw, mask), M)
    dead = (mask[ids.long()] == 0).all(1)
    if bool(dead.any()):
        assert float(ya[dead].float().abs().max()) == 0.0


def test_enabled_count_follows_tensor(small):
    """The enabled count is read once per mask tensor VERSION: an in-place update changes the height of the next call."""
    op, W = small
    x, ids, tw, mask8, nl = shard(W, 2000, "uniform", 8, 0, seed=9)
    Mh = x.shape[0]
    mask = mask8.clone()
    op(x, ids, tw, y=nan_y(Mh, W.H), expert_mask=mask)
    assert op.enabled(mask) == 32 and op._last.cfg.BM == ZO.masked_tile_height(Mh, W.K, W.E, 32) == 32
    mask[:128] = 1  # in place: the same tensor, half of the experts
    y = op(x, ids, tw, y=nan_y(Mh, W.H), expert_mask=mask)
    assert op.enabled(mask) == 128 and op._last.cfg.BM == ZO.masked_tile_height(Mh, W.K, W.E, 128) == 64
    close(y, reference(W, x, ids, tw, mask), Mh)
    other = mask8.clone()  # another tensor
    y = op(x, ids, tw, y=nan_y(Mh, W.H), expert_mask=other)
    assert op._last.cfg.BM == 32
    close(y, reference(W, x, ids, tw, other), Mh)
    y = op(x, ids, tw, y=nan_y(Mh, W.H))  # and no mask: the unmasked rule
    assert op._last.cfg.BM == ZO.tile_height(Mh, W.K, W.E)


# ------------------------------------------------------------------------------------------------ DeepSeek-V3 shards
def test_dsv3_dep_shards():
    """DeepSeek-V3 expert-parallel shards on real routing: the op's height under the mask and the result against
    the fp64 reference (bound: 5e-5 of the elements outside tolerance, bf16 rounding ties of h; measured at most
    2.5e-5) for the grids of the goal matrix and the kernel's own."""
    W = inputs.make_weights("dsv3", "mxfp4", seed=0)
    op = ZO.ZMoeOp(H=W.H, I=W.I, E=W.E, K=W.K, w_dtype="fp4", packed=inputs.preshuffle_mxfp4(W))
    seen = set()
    for ngpu, p, M, routing in ((8, 7, 64, "replay:decode"), (8, 7, 1024, "replay:prefill"), (8, 0, 4096, "replay:prefill"), (4, 3, 1024, "replay:prefill"), (4, 3, 2048, "replay:prefill")):
        x, ids, tw, mask, nl = shard(W, M, routing, ngpu, p, seed=M)
        Mh = x.shape[0]
        bm = ZO.masked_tile_height(Mh, W.K, W.E, nl)
        seen.add(bm)
        assert op.tile_height(Mh, nl) == bm and (M == 64 or bm < ZO.tile_height(Mh, W.K, W.E)), (ngpu, M, Mh)
        ref = reference(W, x, ids, tw, mask)
        for g in (None, 256, 7, 257) if M <= 1024 else (None, 255):
            y = op(x, ids, tw, g=g, y=nan_y(Mh, W.H), expert_mask=mask)
            m = inputs.compare(y, ref)
            assert op._last.cfg.BM == bm and op.status() == 0
            assert not m["nan"] and m["cos"] > 0.9999 and m["n_bad"] <= 5e-5 * Mh * W.H, (ngpu, M, g, m)
    assert op.retries == 0 and seen == {16, 32, 64}
