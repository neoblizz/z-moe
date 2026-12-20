"""Tests of three features of the compute kernel together, namely the sweep schedule, the slab layout and the
column frontier.

The tests cover the bits of y on DeepSeek-V3, a soak on a middle shape and the epoch wrap.  Two tests run
only with ZMOE_ISA_GUARD=1.

    python -m pytest tests/kernel/test_schedule_slab_frontier.py
"""

import dataclasses
import os

import pytest
import torch

from support import inputs
from zmoe.kernel.op import ZMoeOp
from zmoe.kernel.zmoe import FLAG_STRIDE, TAG_VALUES, ZMoe, ZMoeConfig
import test_column_frontier as F

pytestmark = pytest.mark.gpu

DEV = "cuda"
NAN = float("nan")
S = dict(H=7168, I=2048, E=256, K=8)
SHADOW = ("st", "rd", "sc")
S1 = SHADOW + ("u2", "lw", "bw", "fl", "sp")
CFGS = {"s1_slab": dict(shadow=S1, slab_blk=True), "s1_slab_front": dict(shadow=S1, slab_blk=True, frontier=True),
        "slab_front": dict(shadow=SHADOW, slab_blk=True, frontier=True)}
# (M, routing, g, tile height)
PTS = [(64, "replay:decode", 255, 16), (600, "zipf", 64, 16), (300, "uniform", 257, 32), (512, "replay:prefill", None, 32), (1024, "uniform", 256, 64),
       (1024, "replay:prefill", 1000, 64), (4096, "balanced", 256, 128), (2048, "replay:prefill", 257, 128), (2048, "replay:prefill", 7, 128)]
GUARD = pytest.mark.skipif(os.environ.get("ZMOE_ISA_GUARD") != "1", reason="launches builds that were not checked by hand: run with ZMOE_ISA_GUARD=1")


@pytest.fixture(scope="module")
def dsv3_w():
    W = inputs.make_weights("dsv3", "mxfp4", seed=0)
    return W, inputs.preshuffle_mxfp4(W)


@pytest.fixture(scope="module")
def dsv3_ref(dsv3_w):
    W, pk = dsv3_w
    return ZMoeOp(H=W.H, I=W.I, E=W.E, K=W.K, w_dtype="fp4", packed=pk, shadow=(), slab_blk=(), frontier=False)


def run(op, inp, g, bm=None):
    y = torch.full((inp.M, inp.H), NAN, dtype=torch.bfloat16, device=DEV)
    op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=y, bm=bm)
    torch.cuda.synchronize()
    return y


def same(a, b):
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


def test_config():
    d = {f.name: f.default for f in dataclasses.fields(ZMoeConfig)}
    # shadow, slab_blk, frontier and plan_one are on by default (None = on where the configuration can take it)
    assert d["shadow"] is None and d["slab_blk"] is None and d["frontier"] is None and d["kpass"] is False
    c = ZMoeConfig(BM=128, w_dtype="fp4", **S)
    assert c.shadow == S1 and c.slab_blk is True and c.SBF == ("sl32", "pr") and c.frontier is True and c.plan_one is True and c.P1
    t = ZMoeConfig(BM=128, w_dtype="fp4", **S, **TAG_VALUES)  # the old values, explicitly: the kernel of the tag
    assert t.shadow == () and t.SBF == () and t.frontier is False and t.plan_one is False and not t.P1 and t.EMAX == 2**31 - 1
    for kw in CFGS.values():
        c = ZMoeConfig(BM=128, w_dtype="fp4", **S, **kw)
        assert c.slab_bytes == ZMoeConfig(BM=128, w_dtype="fp4", **S).slab_bytes
    c = ZMoeConfig(BM=128, w_dtype="fp4", **S, **CFGS["s1_slab_front"])
    assert c.SBF == ("sl32", "pr") and c.slab_rq == 8 and c.EMAX == 2**24 - 1 and c.shadow == S1
    for bad in (dict(frontier=True, slab_blk=True, slab_q15=True), dict(shadow=("u2",), slab_blk=True), dict(frontier=True, slab_blk=("pr",))):
        with pytest.raises(AssertionError):
            ZMoeConfig(BM=128, w_dtype="fp4", **S, **bad)


@pytest.mark.parametrize("name", list(CFGS))
def test_bits_dsv3(dsv3_w, dsv3_ref, name):
    """A cumulative configuration against the default op: bit-equal at every point, every call twice (the second call
    of a frontier build meets the progress words of the first)."""
    W, pk = dsv3_w
    new = ZMoeOp(H=W.H, I=W.I, E=W.E, K=W.K, w_dtype="fp4", packed=pk, **CFGS[name])
    for ci, (M, routing, g, bm) in enumerate(PTS):
        for s in range(2):
            inp = inputs.make_inputs(M, routing, W, 311 + 2 * ci + s)
            y0 = run(dsv3_ref, inp, g, bm)
            for _ in range(2):
                assert same(run(new, inp, g, bm), y0), (name, M, routing, g, bm)
    assert new.retries == 0 and dsv3_ref.retries == 0 and new.fallbacks == dsv3_ref.fallbacks


@GUARD
@pytest.mark.parametrize("bm", [16, 64, 128])
def test_soak_mid(bm):
    """frontier + slab_blk, the mid shape (rows of 512 quads: the reducers' batched sums with the loads one iteration
    ahead), sorter plan forced, inputs alternating back to back: bit-equal to the default build at nine grids."""
    W = inputs.make_weights("r11_mid", "mxfp4", seed=5)
    pk = inputs.preshuffle_mxfp4(W)
    op, _ = F._pair(W, bm, pk, slab_blk=True)
    # the reference names both fields: since tag zmoe-r11 they are ON by default, and F._pair's reference only names frontier
    ref = ZMoe(ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=bm, w_dtype="fp4", frontier=False, slab_blk=False), packed=pk)
    assert op.cfg.SBF == ("sl32", "pr") and op.cfg.frontier and not ref.cfg.frontier and ref.cfg.SBF == ()
    assert F._soak(op, ref, W, F.MID_CASES + [("one-expert", 700)], F.GS) == (len(F.MID_CASES) + 1) * len(F.GS) * 4


@GUARD
@pytest.mark.parametrize("kw", [dict(), dict(frontier=False), dict(frontier=True), dict(frontier=True, slab_blk=True)], ids=["default", "frontier_off", "frontier", "frontier_slab"])
def test_epoch_wrap(kw):
    """The wrap of the launch counter at ZMoeConfig.EMAX, whatever EMAX is: tests/kernel/test_early_regressions.py::test_epoch_wrap with
    the start at EMAX - 1 instead of 2^31 - 2 (the same test for the default build)."""
    W = inputs.make_weights("m2_small", "bf16", seed=1)
    op = ZMoe(ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=16, **kw), W.Wg, W.Wu, W.W2)
    emax = op.cfg.EMAX
    # EMAX follows the RESOLVED frontier (on by default since tag zmoe-r11; "frontier_off" keeps the 2^31 - 1 wrap covered)
    assert op.cfg.frontier == kw.get("frontier", True)
    assert emax == (2**28 - 1 if op.cfg.frontier else 2**31 - 1)
    inp = inputs.make_inputs(40, "uniform", weights=W, seed=1)
    ref = op(inp.x, inp.topk_ids, inp.topk_w, g=64)
    op.epoch = emax - 1
    for _ in range(3):  # EMAX, wrap to 1, 2: the flags of the first launch (epoch 1) were cleared at the wrap
        y = op(inp.x, inp.topk_ids, inp.topk_w, g=64, y=torch.full((inp.M, W.H), NAN, dtype=torch.bfloat16, device=DEV))
        assert same(y, ref)
    assert op.epoch == 2 and op.retries == 0 and int(op.flags[FLAG_STRIDE // 4 :].max()) == 2
