"""Tests of schedule completion in the MXFP4 sweeps (the ZMoeConfig.shadow features u2, lw, bw, fl and sp).

"u2" runs the interior K steps of a pass in their own loop over pairs of steps, and the other four move two waits
and the stage loads inside that loop.  Only the placement of instructions changes, so y equals the build without
them bit for bit.

    python -m pytest tests/kernel/test_sweep_schedule.py
"""

import dataclasses

import pytest
import torch

from support import inputs
from zmoe.kernel.op import ZMoeOp
from zmoe.kernel.zmoe import ZMoeConfig

pytestmark = pytest.mark.gpu

DEV = "cuda"
NAN = float("nan")
S = dict(H=7168, I=2048, E=256, K=8)
SHADOW = ("st", "rd", "sc")
S1 = SHADOW + ("u2", "lw", "bw", "fl", "sp")
# (M, routing, g, tile height)
PTS = [(64, "uniform", 255, 16), (1, "uniform", 256, 16), (128, "replay:decode", 257, 16), (300, "uniform", 257, 32), (40, "uniform", 2, 32),
       (1024, "uniform", 256, 64), (256, "zipf", 7, 64), (4096, "balanced", 256, 128), (2048, "replay:prefill", 257, 128)]


@pytest.fixture(scope="module")
def dsv3_w():
    W = inputs.make_weights("dsv3", "mxfp4", seed=0)
    return W, inputs.preshuffle_mxfp4(W)


def mk(W, pk, **kw):
    return ZMoeOp(H=W.H, I=W.I, E=W.E, K=W.K, w_dtype="fp4", packed=pk, **kw)


def run(op, inp, g, bm=None):
    y = torch.full((inp.M, inp.H), NAN, dtype=torch.bfloat16, device=DEV)
    op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=y, bm=bm)
    torch.cuda.synchronize()
    return y


def same(a, b):
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


def test_s1_config():
    assert {f.name: f.default for f in dataclasses.fields(ZMoeConfig)}["shadow"] is None  # None = S1: on by default
    assert ZMoeConfig(BM=128, w_dtype="fp4", **S).shadow == S1
    assert ZMoeConfig(BM=128, w_dtype="fp4", shadow=S1, **S).shadow == S1
    for bad in (("u2",), ("st", "rd", "u2"), SHADOW + ("lw",), SHADOW + ("bw", "fl"), SHADOW + ("sp",), S1 + ("zz",), S1 + ("re",)):  # ("re": a feature that is not in the kernel any more)
        with pytest.raises(AssertionError):
            ZMoeConfig(BM=128, w_dtype="fp4", shadow=bad, **S)


def test_s1_bits(dsv3_w):
    """The S1 set against the default op: bit-equal at every point and grid; the default is checked against PyTorch."""
    W, pk = dsv3_w
    ref, new = mk(W, pk, shadow=()), mk(W, pk, shadow=S1)
    for ci, (M, routing, g, bm) in enumerate(PTS):
        for s in range(2):
            inp = inputs.make_inputs(M, routing, W, 211 + 2 * ci + s)
            y0 = run(ref, inp, g, bm)
            if s == 0:
                m = inputs.compare(y0, inp.reference())
                inp._ref.clear()
                assert not m["nan"] and m["n_bad"] <= 256, (M, routing, m)
            assert same(run(new, inp, g, bm), y0), (M, routing, g, bm)
            assert same(run(new, inp, None, bm), run(ref, inp, None, bm)), (M, routing, bm)
    assert new.retries == 0 and ref.retries == 0 and new.fallbacks == ref.fallbacks


@pytest.fixture(scope="module")
def sh_ref(dsv3_w):
    W, pk = dsv3_w
    return mk(W, pk, shadow=SHADOW)


@pytest.mark.parametrize("feat", [("u2",), ("u2", "lw"), ("u2", "lw", "bw", "fl")])
def test_s1_ablation(dsv3_w, sh_ref, feat):
    """The subsets of the experiment: the same bits as the shadow set, whole tiles and K-seam pieces."""
    W, pk = dsv3_w
    new = mk(W, pk, shadow=SHADOW + feat)
    for ci, (M, routing, g, bm) in enumerate([(4096, "balanced", 256, 128), (2048, "replay:prefill", 257, 128), (4096, "replay:prefill", None, 128)]):
        inp = inputs.make_inputs(M, routing, W, 231 + ci)
        assert same(run(new, inp, g, bm), run(sh_ref, inp, g, bm)), (feat, M, routing, g, bm)
    assert new.retries == 0 and new.fallbacks == sh_ref.fallbacks
