"""Tests of decode, where the compute kernel plans by itself from the top-k ids, with no sorter launch and no
plan launch.

The route plan applies when every active expert is one tile (M <= BM) and there is a lane per route (M K <= 256).
The token plan applies up to M = 256.  Every case runs the direct launch against the fp64 reference and compares
it bit for bit with the sorter path on the same op where both plans cut the units alike (always at tile height
16), for every g of the suite.  An expert with more than BM rows raises the status word, and finish() repeats the
call through the sorter.

    python -m pytest tests/kernel/test_decode_plans.py
"""

import pytest
import torch

from support import inputs
from zmoe.kernel.zmoe import ZMoe, ZMoeConfig, grid_rule, schedule
from test_any_grid import GS, REPS, routed, soak, verify, with_routing
from test_mxfp4_weights import make_op

pytestmark = pytest.mark.gpu

DEV = "cuda"
inputs.SHAPES.setdefault("w4_small", (8, 2, 256, 512))
inputs.SHAPES.setdefault("dec_k8", (64, 8, 256, 512))  # 8 routes per token: M <= 16 direct at BM 16


def nan_y(M, H):
    return torch.full((M, H), float("nan"), dtype=torch.bfloat16, device=DEV)


def both(op, inp, g):
    assert op.cfg.direct_ok(inp.M)
    yd = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(inp.M, op.cfg.H), direct=True)
    ys = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(inp.M, op.cfg.H), direct=False)
    verify(op, inp, yd)
    # The direct plan cuts the units equally; the sorter plan cuts by work (kernel/cut.py).  Same pieces
    # (always so for tiles of one cost, e.g. BM 16): same tiles, rows and summation order, so the same bits.
    # Different pieces (tiles of unequal cost): each result against the reference.
    c = op.cfg
    cut_s = [pc for _, pc in op.schedule(g)]  # of the sorter plan just made
    cut_d = [pc for _, pc in schedule(int(op.num_valid[0].item()) // c.BM, c.U, c.CUS if g is None else g, c.XCDS, g is None, c.CUS, c.SEAM)]
    if cut_s == cut_d:
        assert torch.equal(yd.view(torch.int16), ys.view(torch.int16)), "direct plan and sorter plan differ"
    else:
        assert c.nm > 1, "tiles of one row block cost the same: both plans must cut alike"
        verify(op, inp, ys)
    assert op.status() == 0


@pytest.fixture(scope="module", params=["w4_small", "dec_k8"])
def small(request):
    W = inputs.make_weights(request.param, "mxfp4", seed=1)
    return make_op(W, 16), W


@pytest.mark.parametrize("g", GS)
@pytest.mark.parametrize("routing,M", [("uniform", 1), ("uniform", 2), ("uniform", 5), ("uniform", 16), ("zipf", 16), ("one-expert", 16), ("one-expert", 7), ("empty", 13)])
def test_direct_small(small, routing, M, g):
    op, W = small
    for seed in (1, 2):
        both(op, routed(W, routing, M, seed), g)
    assert op.fallbacks == 0


@pytest.mark.parametrize("g", [1, 7, 256, 257])
def test_direct_soak(small, g):
    """Back-to-back unchecked direct launches alternating two routings (stale LDS / slab / flag state)."""
    op, W = small
    assert ZMoe.direct and op.cfg.direct_ok(16)
    soak(op, routed(W, "uniform", 16, 1), routed(W, "zipf", 16, 2), g)
    assert op.fallbacks == 0


def test_direct_not_applicable():
    """Duplicate expert ids in a token: an expert gets more than BM rows -> status 2 -> finish() falls back to
    the sorter path (whose result for duplicate ids is the contract here: bit-equal to it)."""
    W = inputs.make_weights("w4_small", "mxfp4", seed=1)
    op = make_op(W, 16)
    M = 16
    inp = with_routing(W, M, [[3, 3]] * 12 + [[1, 2]] * 4, seed=3, name="dup")  # expert 3: 24 rows
    for g in (1, 64, 256):
        n0 = op.fallbacks
        yd = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H))
        assert op.fallbacks == n0 + 1 and op.status() == 0
        ys = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H), direct=False)
        assert torch.equal(yd.view(torch.int16), ys.view(torch.int16))
    # 16 rows on one expert is still one tile: direct
    inp = with_routing(W, M, [[3, 5]] * 16, seed=4, name="full-tile")
    n0 = op.fallbacks
    both(op, inp, 256)
    assert op.fallbacks == n0
    # unchecked launches cannot be repaired: finish() raises
    inp = with_routing(W, M, [[3, 3]] * 16, seed=5, name="dup2")
    op(inp.x, inp.topk_ids, inp.topk_w, g=64, check=False)
    op(inp.x, inp.topk_ids, inp.topk_w, g=64, check=False)
    with pytest.raises(RuntimeError):
        op.finish()
    op.flags[0] = 0


def test_direct_gates():
    W = inputs.make_weights("dec_k8", "mxfp4", seed=1)
    c16 = ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=16, w_dtype="fp4")
    # 1 = route plan (M <= BM, M K <= 256), 2 = token plan (M <= 256), 0 = the sorter
    assert c16.direct and c16.direct_ok(16) == 1 and c16.direct_ok(17) == 2 and c16.direct_ok(256) == 2 and not c16.direct_ok(257)
    assert not ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=16, w_dtype="fp4", dump_h=True).direct
    c2 = ZMoeConfig(H=W.H, I=W.I, E=W.E, K=2, BM=16, w_dtype="fp4")
    assert c2.direct_ok(16) == 1 and c2.direct_ok(32) == 2  # more tokens than rows of a tile: the token plan
    c32 = ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=32, w_dtype="fp4")  # no LDS left for the route plan's tables
    assert c32.direct_ok(4) == 2 and c32.direct_ok(256) == 2 and not c32.direct_ok(257)
    assert not ZMoeConfig(H=W.H, I=W.I, E=512, K=W.K, BM=32, w_dtype="fp4").direct_ok(64)  # a lane per expert


# ------------------------------------------------------------------------------------------- token plan (M <= 256)
@pytest.mark.parametrize("g", GS)
@pytest.mark.parametrize("routing,M", [("uniform", 17), ("uniform", 64), ("zipf", 100), ("one-expert", 200), ("ragged", 41), ("empty", 256), ("uniform", 256)])
def test_token_plan_small(small, routing, M, g):
    """Several tiles per expert (one-expert: M rows on each of K experts), bit-equal to the sorter path."""
    op, W = small
    assert op.cfg.direct_ok(M) == 2
    both(op, routed(W, routing, M, 1), g)
    assert op.fallbacks == 0


@pytest.mark.parametrize("bm", [32, 64])
@pytest.mark.parametrize("routing,M", [("uniform", 3), ("zipf", 100), ("one-expert", 200), ("uniform", 256)])
def test_token_plan_tall_tiles(bm, routing, M):
    """BM 32 / 64 have no LDS for the route plan: every M <= 256 takes the token plan."""
    W = inputs.make_weights("dec_k8", "mxfp4", seed=1)
    op = make_op(W, bm)
    assert op.cfg.direct_ok(M) == 2
    for g in (1, 7, 256, 257):
        both(op, routed(W, routing, M, 1), g)
    both(op, routed(W, routing, M, 2), None)
    assert op.fallbacks == 0


@pytest.mark.parametrize("g", [1, 7, 256, 257])
def test_token_plan_soak(small, g):
    op, W = small
    soak(op, routed(W, "uniform", 64, 1), routed(W, "zipf", 100, 2), g)
    assert op.fallbacks == 0


def test_token_plan_not_applicable():
    """A token that names an expert twice: status 2 -> finish() repeats the call through the sorter."""
    W = inputs.make_weights("w4_small", "mxfp4", seed=1)
    op = make_op(W, 16)
    M = 40
    inp = with_routing(W, M, [[3, 3]] * 12 + [[1, 2]] * 28, seed=3, name="dup")
    assert op.cfg.direct_ok(M) == 2
    for g in (1, 64, 256, None):
        n0 = op.fallbacks
        yd = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H))
        assert op.fallbacks == n0 + 1 and op.status() == 0
        ys = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H), direct=False)
        assert torch.equal(yd.view(torch.int16), ys.view(torch.int16))


@pytest.fixture(scope="module")
def dsv3():
    W = inputs.make_weights("dsv3", "mxfp4", seed=0)
    return make_op(W, 16), W


@pytest.mark.parametrize("g", GS)
@pytest.mark.parametrize("routing,M", [("uniform", 1), ("uniform", 4), ("uniform", 16), ("zipf", 16), ("one-expert", 16), ("uniform", 64), ("zipf", 256)])
def test_direct_dsv3(dsv3, routing, M, g):
    op, W = dsv3
    both(op, routed(W, routing, M, 0), g)
    assert op.fallbacks == 0
    if g in (64, 256):
        soak(op, routed(W, routing, M, 0), routed(W, routing, M, 1), g, reps=min(REPS, 6))


# ------------------------------------------------------------------------------------------- grid rule (g = None)
def test_grid_rule_host():
    """The rule's grid: never more workers than the grid or the units; when it differs from min(g, T) every
    worker owns a slice of ONE tile, the slices equal within one unit (3 slices of a 32-unit tile are 10 / 11 / 11);
    g >= tiles * U keeps one worker per unit."""
    U = 32
    for tiles in list(range(1, 300)) + [511, 1000]:
        for g in (1, 2, 7, 64, 255, 256, 257):
            T = tiles * U
            ge = grid_rule(tiles, U, g)
            assert 1 <= ge <= min(g, T)
            sch = schedule(tiles, U, g, auto=True)
            work = [p for _, p in sch if p]
            assert len(work) == ge and sum(b - a for p in work for _, a, b in p) == T
            if ge != min(g, T):
                sizes = {b - a for p in work for _, a, b in p}
                assert tiles < g and all(len(p) == 1 for p in work) and max(sizes) - min(sizes) <= 1
                assert len(sizes) == 1 or ge == 3 * tiles
    assert grid_rule(8, 32, 256) == 256 and grid_rule(29, 32, 256) == 232 and grid_rule(95, 32, 256) == 190
    assert grid_rule(221, 32, 256) == 221 and grid_rule(256, 32, 256) == 256 and grid_rule(257, 32, 256) == 256
    assert grid_rule(75, 32, 256) == 225 and grid_rule(64, 32, 256) == 256 and grid_rule(86, 32, 256) == 172  # 3 slices: 65 .. 85 tiles
    # between 128 and about 154 tiles one workgroup per tile is too slow: the cut grid (measured)
    assert grid_rule(130, 32, 256) == 256 and grid_rule(140, 32, 256) == 256 and grid_rule(159, 32, 256) == 159


@pytest.mark.parametrize("routing,M", [("uniform", 1), ("uniform", 5), ("uniform", 16), ("zipf", 40), ("one-expert", 50), ("uniform", 700), ("empty", 20)])
def test_auto_grid_small(small, routing, M):
    op, W = small
    for seed in (1, 2):
        inp = routed(W, routing, M, seed)
        ya = op(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(M, W.H))  # g = None: the rule
        verify(op, inp, ya)
        op.plan(inp.topk_ids, inp.topk_w)
        ge = grid_rule(int(op.num_valid[0].item()) // op.cfg.BM, op.cfg.U, op.cfg.CUS, op.cfg.CUS, op.cfg.SEAM)
        ye = op(inp.x, inp.topk_ids, inp.topk_w, g=ge, y=nan_y(M, W.H))
        verify(op, inp, ye)  # (not bit-equal: the reducers' shares, hence the fp32 summation order, follow the grid)
    soak(op, routed(W, routing, M, 1), routed(W, routing, M, 2), None)


@pytest.mark.parametrize("routing,M", [("uniform", 1), ("uniform", 4), ("uniform", 16), ("uniform", 24), ("uniform", 64), ("zipf", 64), ("uniform", 256)])
def test_auto_grid_dsv3(dsv3, routing, M):
    op, W = dsv3
    inp = routed(W, routing, M, 0)
    ya = op(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(M, W.H))
    verify(op, inp, ya)
    op.plan(inp.topk_ids, inp.topk_w)
    ge = grid_rule(int(op.num_valid[0].item()) // op.cfg.BM, op.cfg.U, op.cfg.CUS, op.cfg.CUS, op.cfg.SEAM)
    ye = op(inp.x, inp.topk_ids, inp.topk_w, g=ge, y=nan_y(M, W.H))
    verify(op, inp, ye)
    soak(op, inp, routed(W, routing, M, 1), None, reps=min(REPS, 6))
