"""Tests of the work-based cut of the plan kernel (zmoe/kernel/cut.py).

  1. On the host the closed form gives every unit to one rank, the cuts are monotone, and the
     (first writer, writers) of every tile are the ranks that hold a unit of it, for any grid and
     any snap constants.
  2. On the device the plan kernel's table equals the host mirror, word for word.
  3. The result matches the reference for g in {1, 2, 7, 64, 255, 256, 257} on routings that reach every case of
     the rule: more tiles than ranks, fewer tiles than ranks, one huge expert, replayed routing, all tiles equal.

    python -m pytest tests/kernel/test_work_cut.py
"""

import random

import pytest
import torch

from support import inputs
from zmoe.kernel import cut as ZC
from zmoe.kernel.zmoe import CUT_HDR, TW_SH, ZMoe, ZMoeConfig, cut_tw

pytestmark = pytest.mark.gpu

DEV = "cuda"
GS = [1, 2, 7, 64, 255, 256, 257]
inputs.SHAPES.setdefault("cut_small", (16, 4, 256, 512))  # E, K, H, I: 8 units per tile


def test_host_cut_properties():
    rnd = random.Random(7)
    seen = dict(flat=0, snapped=0, seams=0)
    for _ in range(4000):
        nm, U = rnd.choice([1, 2, 4, 8]), rnd.choice([1, 2, 4, 8, 32])
        nt = rnd.randint(1, rnd.choice([3, 20, 400]))
        nme = [rnd.randint(1, nm) for _ in range(nt)]
        if rnd.random() < 0.2:
            nme = [nme[0]] * nt
        g = rnd.choice(GS + [1000, nt, max(1, nt // 2), 2 * nt])
        base = rnd.choice([ZC.model(7168, 0.53125, nm), ZC.model_physical(7168, 0.53125), ZC.model_physical(256, 2.0)])  # any cost model: the production one, the physical one
        ge, cut, tw = ZC.cut_table(nme, U, g, base.but(snap_f=rnd.choice([0, 512, 1024, 4096, 100000]), snap_s=rnd.choice([0, 100, 400, 2000])))
        assert 1 <= ge <= min(g, nt * U)
        ZC.check_table(nme, U, ge, cut, tw)
        seen["snapped"] += sum(1 for w in range(1, ge) if cut[w] % U == 0)
        seen["seams"] += sum(1 for w in range(1, ge) if cut[w] % U)
    assert seen["snapped"] > 1000 and seen["seams"] > 1000
    # equally filled tiles: the equal-unit cut of the closed form w T // ge
    for nt, U, g in ((256, 32, 256), (97, 32, 256), (512, 32, 256), (5, 8, 7), (300, 4, 64)):
        for m in (ZC.model_fit37(4).but(snap_f=0), ZC.model_fit37(4), ZC.model_physical(7168, 0.53125)):
            ge, cut, _ = ZC.cut_table([2] * nt, U, g, m)
            assert ge == min(g, nt * U) and cut == [w * nt * U // ge for w in range(ge + 1)]
    # one tile per rank with moderately unequal tiles: whole tiles (count line), no seam
    for m in (ZC.model_fit37(4), ZC.model_physical(7168, 0.53125)):
        ge, cut, tw = ZC.cut_table([2, 3] * 128, 32, 256, m)
        assert cut == [32 * w for w in range(257)] and all(x == (t, 1) for t, x in enumerate(tw))


def _routing(kind, M, E, K, seed):
    g = torch.Generator().manual_seed(seed)
    if kind == "huge":  # every token routes to expert 0; the other slots are spread
        ids = torch.stack([torch.cat([torch.zeros(1, dtype=torch.long), 1 + torch.randperm(E - 1, generator=g)[: K - 1]]) for _ in range(M)])
    elif kind == "two":  # all work on two experts' tiles next to many one-row tiles
        ids = torch.empty((M, K), dtype=torch.long)
        for i in range(M):
            rest = [e for e in torch.randperm(E, generator=g).tolist() if e not in (3, 4, 5, 6, E - 2)][: K - 2]
            ids[i] = torch.tensor(([3, E - 2] if i % 8 else [(i // 8) % 3 + 4, E - 2]) + rest)
    else:
        raise ValueError(kind)
    w = torch.softmax(torch.randn(M, K, generator=g), dim=1).float()
    return ids.to(torch.int32).to(DEV).contiguous(), w.to(DEV).contiguous()


def _table(op, g):
    """(ge, cut, tw) as the plan kernel wrote them, and the host mirror from the same sorted rows."""
    torch.cuda.synchronize()
    nme = op.tile_blocks()
    c = op.cuts.cpu().tolist()
    ge = c[0]
    assert c[1] == g
    dev = (ge, c[CUT_HDR : CUT_HDR + ge + 1], [(c[cut_tw(g) + t] & ((1 << TW_SH) - 1), c[cut_tw(g) + t] >> TW_SH) for t in range(len(nme))])
    return nme, dev, ZC.cut_table(nme, op.cfg.U, g, op.cost)


@pytest.fixture(scope="module")
def small_w():
    return inputs.make_weights("cut_small", "mxfp4", seed=3)


@pytest.fixture(scope="module", params=[16, 32, 64])
def small(request, small_w):
    W = small_w
    return ZMoe(ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=request.param, w_dtype="fp4"), packed=inputs.preshuffle_mxfp4(W)), W


CASES = [("uniform", 5), ("uniform", 37), ("uniform", 300), ("zipf", 150), ("zipf", 700), ("huge", 90), ("huge", 400), ("two", 333), ("balanced", 64), ("balanced", 256)]


@pytest.mark.parametrize("routing,M", CASES)
def test_device_table_and_result(small, routing, M):
    op, W = small
    if routing in ("huge", "two"):
        inp = inputs.make_inputs(M, "uniform", weights=W, seed=11)
        inp.topk_ids, inp.topk_w = _routing(routing, M, W.E, W.K, 5)
    else:
        inp = inputs.make_inputs(M, routing, weights=W, seed=11)
    ref = inp.reference()
    seams = 0
    for g in GS + [1000]:
        y = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=torch.full((M, W.H), float("nan"), dtype=torch.bfloat16, device=DEV), direct=False)
        nme, dev, host = _table(op, g)
        assert dev == host, (routing, M, g, nme)
        ZC.check_table(nme, op.cfg.U, *dev)
        seams += sum(1 for w in range(1, dev[0]) if dev[1][w] % op.cfg.U)
        m = inputs.compare(y, ref)
        assert not m["nan"] and m["n_bad"] == 0 and op.status() == 0, (routing, M, g, m)
        # the table is remade when compute() runs at another grid than the plan
        g2 = g + 3
        op._buffers(M, g2)
        y2 = torch.full((M, W.H), float("nan"), dtype=torch.bfloat16, device=DEV)
        op.plan(inp.topk_ids, inp.topk_w, g=g)
        op.compute(inp.x, y2, g2)
        op.finish()
        assert _table(op, g2)[1] == _table(op, g2)[2]
        m = inputs.compare(y2, ref)
        assert not m["nan"] and m["n_bad"] == 0, (routing, M, g2, m)
    assert op.retries == 0


@pytest.mark.parametrize("BM", [32, 64])
@pytest.mark.parametrize("routing,M", [("replay:prefill", 1024), ("replay:prefill", 512), ("replay:decode", 256), ("zipf", 512), ("huge", 320)])
def test_dsv3_cut(routing, M, BM):
    """DeepSeek-V3 shape, real routing and the adversarial one: every g, table against the mirror, result against the reference.
    (lock_on=False: the PRODUCTION cut and its mirror ZC.cut_table; where the lock rule locks the table is the lock line's,
    whose mirror is ZC.lock_table: tests/kernel/test_lock_rule.py::test_dsv3_lock, tests/kernel/test_plan_one_lock.py.)"""
    W = inputs.make_weights("dsv3", "mxfp4", seed=0)
    op = ZMoe(ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=BM, w_dtype="fp4", lock_on=False), packed=inputs.preshuffle_mxfp4(W))
    inp = inputs.make_inputs(M, "uniform" if routing == "huge" else routing, weights=W, seed=0)
    if routing == "huge":
        inp.topk_ids, inp.topk_w = _routing(routing, M, W.E, W.K, 5)
    ref = inp.reference()
    for g in GS + [None]:  # None: the grid rule may align pieces instead, but only when the tiles cost about the same
        y = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=torch.full((M, W.H), float("nan"), dtype=torch.bfloat16, device=DEV), direct=False)  # the sorter plan (M <= 256 would plan in the kernel)
        nme, dev, host = _table(op, 256 if g is None else g)
        assert dev == host
        assert bool(int(op.cuts[2].item()) & 2) == ZC.tiles_near_equal(nme, op.cfg.U, op.cost)
        if g is None:
            sch = [p for _, p in op.schedule(None) if p]
            assert sum(b - a for p in sch for _, a, b in p) == len(nme) * op.cfg.U
            if not ZC.tiles_near_equal(nme, op.cfg.U, op.cost):
                assert len(sch) == dev[0]  # the cut table's ranks work, not the aligned grid
        m = inputs.compare(y, ref)
        assert not m["nan"] and m["n_bad"] <= 100 and m["cos"] > 0.99999 and op.status() == 0, (routing, M, BM, g, m)
    del op, W
    torch.cuda.empty_cache()
