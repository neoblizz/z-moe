"""Tests of the register budget of the tall builds (ZMoeConfig.zreg).

zreg takes the initial zero of the accumulators from one scalar register in place of a constant per accumulator.
It changes registers and the instructions around the sweeps and no bit of the result.  The build with it equals
the build without it for every g of the suite, on uniform, skewed and adversarial routing, with direct and
sorter plans and with MXFP4 and bf16 weights.

    python -m pytest tests/kernel/test_register_budget.py
"""

import dataclasses

import pytest
import torch

from support import inputs
from zmoe.kernel.zmoe import ZMoe, ZMoeConfig
from test_any_grid import routed
from test_mxfp4_weights import make_op

pytestmark = pytest.mark.gpu

DEV = "cuda"
GS = [1, 2, 7, 64, 255, 256, 257, None]  # the goal matrix's grids and the production call
inputs.SHAPES.setdefault("cut_small", (16, 4, 256, 512))  # E, K, H, I: 8 units per tile
inputs.SHAPES.setdefault("m2_small", (8, 2, 256, 512))
CASES = [("uniform", 33), ("zipf", 700), ("one-expert", 50), ("uniform", 1), ("uniform", 3), ("empty", 20), ("ragged", 41), ("balanced", 256)]


def nan_y(M, H):
    return torch.full((M, H), float("nan"), dtype=torch.bfloat16, device=DEV)


def test_field_and_rule():
    kw = dict(H=7168, I=2048, E=256, K=8, w_dtype="fp4")
    f = {x.name: x.default for x in dataclasses.fields(ZMoeConfig)}
    assert f["zreg"] is None
    assert ZMoeConfig(BM=128, **kw).ZR is False  # the default build: the instructions as they were
    for lever in ("slab_q15",):
        assert ZMoeConfig(BM=128, **{lever: True}, **kw).ZR is True
    assert ZMoeConfig(BM=128, zreg=True, **kw).ZR is True
    assert ZMoeConfig(BM=128, zreg=False, slab_q15=True, **kw).ZR is False  # named off next to a lever: the build without it, for an A / B comparison
    c = ZMoeConfig(BM=128, slab_q15=True, **kw)
    assert dataclasses.replace(c, slab_q15=False).ZR is False  # the fp32 twin of a q15 op: the default build again


@pytest.fixture(scope="module", params=[("cut_small", "mxfp4", 16), ("cut_small", "mxfp4", 64), ("cut_small", "mxfp4", 128), ("m2_small", "bf16", 16), ("m2_small", "bf16", 64)], ids=lambda p: f"{p[0]}-{p[1]}-{p[2]}")
def pair(request):
    shape, wd, bm = request.param
    W = inputs.make_weights(shape, wd, seed=1)
    # zreg is named on both sides: the default build has it ON at MXFP4 tile height 64 with
    # paired slab stores (kernel/config.py ZMoeConfig.ZR), so "the default" is no longer the zreg-off build at every height.
    return make_op(W, bm, zreg=False), make_op(W, bm, zreg=True), W


@pytest.mark.parametrize("routing,M", CASES)
def test_zreg_keeps_every_bit(pair, routing, M):
    a, b, W = pair
    assert not a.cfg.ZR and b.cfg.ZR
    inp = routed(W, routing, M, 1)
    for g in GS:
        for direct in ((True, False) if a.cfg.direct_ok(M) else (False,)):
            ya = a(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H), direct=direct)
            yb = b(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H), direct=direct)
            assert a.status() == 0 and b.status() == 0
            assert not torch.isnan(ya.float()).any()
            assert torch.equal(ya.view(torch.int16), yb.view(torch.int16)), (routing, M, g, direct)


@pytest.mark.parametrize("lever", [None, "slab_q15"])
@pytest.mark.parametrize("routing,M,BM", [("replay:prefill", 2048, 128), ("replay:prefill", 1024, 64), ("replay:decode", 256, 32), ("replay:decode", 64, 16), ("uniform", 16, 16)])
def test_dsv3_zreg_keeps_every_bit(routing, M, BM, lever):
    """DeepSeek-V3, every tile height, the default build and the q15 slab, with direct plans at M <= 256."""
    W = inputs.make_weights("dsv3", "mxfp4", seed=0)
    pk = inputs.preshuffle_mxfp4(W)
    kw = dict(H=W.H, I=W.I, E=W.E, K=W.K, BM=BM, w_dtype="fp4", **({lever: True} if lever else {}))
    a, b = ZMoe(ZMoeConfig(zreg=False, **kw), packed=pk), ZMoe(ZMoeConfig(zreg=True, **kw), packed=pk)
    assert not a.cfg.ZR and b.cfg.ZR
    inp = inputs.make_inputs(M, routing, weights=W, seed=0)
    for g in GS:
        ya = a(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H))
        yb = b(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H))
        assert a.status() == 0 and b.status() == 0 and not torch.isnan(ya.float()).any()
        assert torch.equal(ya.view(torch.int16), yb.view(torch.int16)), (routing, M, BM, lever, g)
