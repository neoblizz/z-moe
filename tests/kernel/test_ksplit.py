"""The K-split pass for one unit (ZMoeConfig.ksplit_on, off by default).

In a one-unit gate / up pass of a tile with one real row block every wavefront sweeps a quarter of K for all 64
neurons, and the four partial sums meet in LDS.  A call takes the pass when it has no more units than compute
units; every other gate / up pass of such a call sums K in the same four quarters, so h has the same bits for
every g.

    python -m pytest tests/kernel/test_ksplit.py
"""

import pytest
import torch

from support import inputs
from zmoe.kernel import zmoe as Z
from test_decode_plans import both, nan_y
from test_any_grid import GS, routed, soak, verify
from test_mxfp4_weights import make_op

pytestmark = pytest.mark.gpu

inputs.SHAPES.setdefault("ks_1024", (8, 2, 1024, 256))  # E, K, H, I: 4 units per tile
inputs.SHAPES.setdefault("ks_1536", (16, 4, 1536, 384))  # 6 units per tile
inputs.SHAPES.setdefault("ks_2560", (8, 2, 2560, 128))  # 2 units per tile


@pytest.fixture(scope="module", params=["ks_1024", "ks_1536", "ks_2560"])
def ks(request):
    W = inputs.make_weights(request.param, "mxfp4", seed=1)
    op = make_op(W, 16, ksplit_on=True)
    assert op.cfg.ksplit and 1 in op.cfg.g_slots(1)[1:]
    return op, W


@pytest.mark.parametrize("g", GS)
@pytest.mark.parametrize("routing,M", [("uniform", 1), ("uniform", 2), ("uniform", 5), ("zipf", 16), ("one-expert", 7), ("uniform", 40), ("one-expert", 100), ("uniform", 200)])
def test_ksplit(ks, routing, M, g):
    op, W = ks
    for seed in (1, 2):
        both(op, routed(W, routing, M, seed), g)
    assert op.fallbacks == 0


def units(op, inp):
    cnt = torch.bincount(inp.topk_ids.flatten().long(), minlength=op.cfg.E)
    return int(((cnt + op.cfg.BM - 1) // op.cfg.BM).sum()) * op.cfg.U


def test_ksplit_modes():
    """Both kinds of call exist in this suite: no more units than CUs (K split), and more (plain passes)."""
    W = inputs.make_weights("ks_1536", "mxfp4", seed=1)
    op = make_op(W, 16, ksplit_on=True)
    assert units(op, routed(W, "uniform", 1, 1)) <= op.cfg.CUS and units(op, routed(W, "uniform", 40, 1)) <= op.cfg.CUS
    assert units(op, routed(W, "uniform", 200, 1)) > op.cfg.CUS and units(op, routed(W, "uniform", 600, 1)) > op.cfg.CUS


@pytest.mark.parametrize("g", [1, 7, 64, 256, 257, 1000])
def test_ksplit_sorter_plan(ks, g):
    """M > 256: the sorter plan (more units than CUs on the 6-unit shape: the plain passes of a K-split build)."""
    op, W = ks
    inp = routed(W, "uniform", 600, 1)
    verify(op, inp, op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(600, W.H)))
    assert op.status() == 0


@pytest.mark.parametrize("name", ["ks_1024", "ks_1536"])
@pytest.mark.parametrize("routing,M", [("uniform", 1), ("uniform", 5), ("zipf", 16), ("uniform", 40), ("uniform", 200)])
def test_ksplit_h(name, routing, M):
    """h (dump build) has the same bits at every g: one-unit pieces (K-split pass), wide and masked passes (quarter
    sums) and their mixes; and the normal build gives the dump build's y bit for bit on the same plan."""
    W = inputs.make_weights(name, "mxfp4", seed=1)
    op = make_op(W, 16, ksplit_on=True)
    oph = make_op(W, 16, dump_h=True, ksplit_on=True)
    assert oph.cfg.ksplit
    inp = routed(W, routing, M, 1)
    hd0 = None
    for g in (1, 2, 3, 7, 64, 255, 256, 257, 1000):
        oph._buffers(M, max(g, 256))
        oph.hd.fill_(float("nan"))
        y = oph(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H))
        nv = int(oph.num_valid[0].item())
        h = oph.hd[:nv].clone()
        if hd0 is None:
            hd0 = h
        assert torch.equal(h.view(torch.int16), hd0.view(torch.int16)), f"h depends on g ({g})"
        verify(op, inp, y)
        yn = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H), direct=False)
        assert torch.equal(yn.view(torch.int16), y.view(torch.int16)), f"dump build and normal build differ at g={g}"


@pytest.mark.parametrize("routing,M", [("uniform", 1), ("uniform", 3), ("zipf", 16), ("uniform", 64)])
def test_ksplit_grid_rule(ks, routing, M):
    op, W = ks
    both(op, routed(W, routing, M, 3), None)


@pytest.mark.parametrize("g", [1, 7, 256, 257])
def test_ksplit_soak(ks, g):
    op, W = ks
    soak(op, routed(W, "uniform", 16, 1), routed(W, "zipf", 16, 2), g)


def test_ksplit_bm32():
    """BM 32 (token plan only): tiles of one and of two real row blocks; only the former take the K split."""
    W = inputs.make_weights("ks_1536", "mxfp4", seed=1)
    op = make_op(W, 32, ksplit_on=True)
    assert op.cfg.ksplit
    for routing, M in (("uniform", 1), ("uniform", 24), ("one-expert", 40), ("zipf", 100)):
        for g in (1, 7, 256, 257, None):
            both(op, routed(W, routing, M, 1), g)


def test_ksplit_against_plain():
    """The same launches on a build without the K split (same op otherwise): both within the reference tolerance and
    equal up to the rounding of h (the partial sums are added in another order: at most a few bf16 ulps in a few
    elements).  That the K-split pass runs is measured, not asserted here: the
    gate / up stamp of a one-unit piece."""
    W = inputs.make_weights("ks_1536", "mxfp4", seed=1)
    op = make_op(W, 16, ksplit_on=True)
    plain = make_op(W, 16)  # the default build: no K split
    assert op.cfg.ksplit and not plain.cfg.ksplit
    for routing, M in (("uniform", 1), ("uniform", 5), ("zipf", 16), ("uniform", 40)):
        inp = routed(W, routing, M, 1)
        assert units(op, inp) <= op.cfg.CUS  # calls that take the K split
        for g in (7, 256, None):
            ya = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H))
            yb = plain(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H))
            verify(op, inp, ya)
            verify(plain, inp, yb)
            ne = ya.view(torch.int16) != yb.view(torch.int16)
            assert int(ne.sum()) <= ya.numel() // 1000, int(ne.sum())
            assert (ya.float() - yb.float()).abs().max().item() <= 1e-2 * yb.float().abs().max().item()


def test_ksplit_gate():
    kw = dict(I=256, E=8, K=2, w_dtype="fp4", ksplit_on=True)
    assert not Z.ZMoeConfig(H=1024, BM=16, I=256, E=8, K=2, w_dtype="fp4").ksplit  # off by default
    assert Z.ZMoeConfig(H=1024, BM=16, **kw).ksplit and Z.ZMoeConfig(H=7168, BM=32, **kw).ksplit
    assert not Z.ZMoeConfig(H=512, BM=16, **kw).ksplit  # one K step per wavefront: shorter than the lookahead
    assert not Z.ZMoeConfig(H=1280, BM=16, **kw).ksplit  # no whole 128-wide K steps per wavefront
    assert not Z.ZMoeConfig(H=1024, BM=64, **kw).ksplit  # 14 fragments per ring slot: no free half
    assert not Z.ZMoeConfig(H=1024, I=256, E=8, K=2, BM=16, w_dtype="bf16", ksplit_on=True).ksplit
