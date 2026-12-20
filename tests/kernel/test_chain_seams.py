"""Chain seams (ZMoeConfig.chain_on, off by default; zmoe/kernel/cut.py).

Host: the chain cut gives every unit to one rank; every tile has either its K pieces or one down projection by
its owner; an owner waits only for lower ranks.  Device: the table equals the host mirror and y matches the
reference, also with delayed workgroups.  The tests of this file share counters and run in one process.

    python -m pytest tests/kernel/test_chain_seams.py
"""

import random

import pytest
import torch

from support import inputs
from zmoe.kernel import cut as ZC
from zmoe.kernel import ktime
from zmoe.kernel.zmoe import CUT_HDR, TW_SH, ZMoe, ZMoeConfig, cut_tw, xcd_rank

pytestmark = pytest.mark.gpu

DEV = "cuda"
GS = [1, 2, 3, 7, 64, 255, 256, 257, 1000]
inputs.SHAPES.setdefault("cut_small", (16, 4, 256, 512))  # E, K, H, I: 8 units per tile


def test_off_by_default():
    assert ZMoeConfig(H=256, I=512, E=16, K=4).chain_on is False and ZMoeConfig(H=256, I=512, E=16, K=4).stall == ()
    m = ZC.model(7168, 0.53125, 8)
    for nme, g in (([1, 8, 3, 2] * 50, 256), ([2] * 300, 64)):
        ge, cut, kinds, tw = ZC.plan_table(nme, 32, g, m, False)
        assert (ge, cut, tw) == ZC.cut_table(nme, 32, g, m) and not any(kinds)


def test_host_chain_properties():
    rnd = random.Random(11)
    seen = dict(last=0, more=0, kseam=0, zero=0, multi=0)
    for _ in range(3000):
        nm, U = rnd.choice([1, 2, 4, 8]), rnd.choice([1, 2, 4, 8, 32])
        nt = rnd.randint(1, rnd.choice([3, 20, 400]))
        nme = [rnd.randint(1, nm) for _ in range(nt)]
        if rnd.random() < 0.2:
            nme = [nme[0]] * nt
        g = rnd.choice(GS + [nt, max(1, nt // 2), 2 * nt])
        base = rnd.choice([ZC.model(7168, 0.53125, nm), ZC.model_physical(7168, 0.53125)])
        m = base.but(chain_k=rnd.choice([1024, 1024, 700, 2048]), dshare=rnd.choice([379, 379, 150, 800]), snap_f=rnd.choice([0, 1536]))
        ge, cut, kinds, tw = ZC.plan_table(nme, U, g, m, True)
        assert ge == ZC.cut_table(nme, U, g, m)[0]  # the same ranks work
        ZC.check_chain(nme, U, ge, cut, kinds, tw)
        seen["last"] += kinds.count(1)
        seen["more"] += kinds.count(3)
        seen["kseam"] += sum(1 for w in range(1, ge) if cut[w] % U and not kinds[w])
        for w in range(ge):
            for t, a, b, md, wt in ZC.chain_pieces(w, ge, cut, kinds, U):
                seen["zero"] += md == 2 and a == b
                seen["multi"] += md == 2 and len(wt) > 1
    assert min(seen.values()) > 50, seen
    # the rule: with chain_k = 1024 a chain tile has one cut, and what is published fits the share less the lump
    m = ZC.model(7168, 0.53125, 8)
    for seed in range(20):
        rnd = random.Random(seed)
        nme = [rnd.choice([1, 1, 2, 4, 8]) for _ in range(rnd.randint(200, 500))]
        ge, cut, kinds, tw = ZC.plan_table(nme, 32, 256, m, True)
        assert 3 not in kinds
        C = sum(ZC.cost_blocks(n, 32, m) for n in nme)
        for w in range(ge):
            for t, a, b, md, _ in ZC.chain_pieces(w, ge, cut, kinds, 32):
                if md == 1:
                    c, d = ZC.cost_blocks(nme[t], 32, m), ZC.lump_blocks(nme[t], 32, m)
                    assert (b - a) * (c - d) * ge <= 32 * (C - d * ge) + (c - d) * ge // 2  # (half a unit of rounding)


def _close(m, M):
    """Against the fp64 reference, as tests/kernel/test_op.py: strict up to M = 700 on the small shape; above, the
    acceptance of test_dsv3_cut (a few elements at bf16 rounding ties of h, the same with the default build)."""
    return not m["nan"] and m["cos"] > 0.99999 and m["n_bad"] <= (0 if M <= 700 else 100)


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


def _inputs(routing, M, W):
    if routing in ("huge", "two"):
        inp = inputs.make_inputs(M, "uniform", weights=W, seed=11)
        inp.topk_ids, inp.topk_w = _routing(routing, M, W.E, W.K, 5)
        return inp
    return inputs.make_inputs(M, routing, weights=W, seed=11)


def _table(op, g):
    """(ge, cut, kinds, tw) as the plan kernel wrote them, and the host mirror from the same sorted rows."""
    torch.cuda.synchronize()
    nme = op.tile_blocks()
    c = op.cuts.cpu().tolist()
    ge = c[0]
    assert c[1] == g
    cw = c[CUT_HDR : CUT_HDR + ge + 1]
    tw = [(c[cut_tw(g) + t] & ((1 << TW_SH) - 1), c[cut_tw(g) + t] >> TW_SH) for t in range(len(nme))]
    dev = (ge, [x & ((1 << ZC.CM_SH) - 1) for x in cw], [x >> ZC.CM_SH for x in cw], tw)
    return nme, dev, ZC.plan_table(nme, op.cfg.U, g, op.cost, True)


def _op(W, packed, bm, chain_k=1024, share=None, **kw):
    class Op(ZMoe):
        def cost_model(self):
            return super().cost_model().but(chain_k=chain_k)

    cfg = ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=bm, w_dtype="fp4", chain_on=True, **kw)
    return Op(cfg, share=share) if share is not None else Op(cfg, packed=packed)


@pytest.fixture(scope="module")
def small_w():
    W = inputs.make_weights("cut_small", "mxfp4", seed=3)
    return W, inputs.preshuffle_mxfp4(W)


@pytest.fixture(scope="module", params=[(16, 1024), (32, 1024), (64, 2048), (128, 1024), (16, 2048)], ids=lambda p: f"bm{p[0]}-ck{p[1]}")
def small(request, small_w):
    W, packed = small_w
    bm, ck = request.param
    SEEN.update(last=0, more=0, kseam=0, multi=0)  # per build
    return _op(W, packed, bm, ck), ZMoe(ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=bm, w_dtype="fp4"), packed=packed), W


SEEN = {}
CASES = [("uniform", 37), ("uniform", 300), ("zipf", 700), ("huge", 400), ("huge", 1500), ("two", 333), ("balanced", 256), ("uniform", 3000), ("zipf", 2500)]


@pytest.mark.parametrize("routing,M", CASES)
def test_device_table_and_result(small, routing, M):
    op, _, W = small
    inp = _inputs(routing, M, W)
    ref = inp.reference()
    U = op.cfg.U
    for g in GS:
        y = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=torch.full((M, W.H), float("nan"), dtype=torch.bfloat16, device=DEV), direct=False)
        nme, dev, host = _table(op, g)
        assert dev == tuple(host), (routing, M, g, nme)
        ZC.check_chain(nme, U, *dev)
        ge, cut, kinds, _ = dev
        SEEN["last"] += kinds.count(1)
        SEEN["more"] += kinds.count(3)
        SEEN["kseam"] += sum(1 for w in range(1, ge) if cut[w] % U and not kinds[w])
        SEEN["multi"] += sum(1 for w in range(ge) for p in ZC.chain_pieces(w, ge, cut, kinds, U) if p[3] == 2 and len(p[4]) > 1)
        m = inputs.compare(y, ref)
        assert _close(m, M) and op.status() == 0, (routing, M, g, m)
        y2 = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=torch.full((M, W.H), float("nan"), dtype=torch.bfloat16, device=DEV), direct=False)
        assert torch.equal(y.view(torch.int16), y2.view(torch.int16)), (routing, M, g)  # bitwise repeatable at fixed g
    assert op.retries == 0


def test_every_case_of_the_rule_ran(small):
    """(after the cases above, per build) chain cuts, K seams next to them and - with chain_k = 2048 - tiles with
    several publishers were all exercised on the device."""
    op = small[0]
    assert SEEN["last"] > 100 and SEEN["kseam"] > 100, SEEN
    if op.cost.chain_k > 1024 and op.cfg.BM == 16:
        assert SEEN["more"] > 0 and SEEN["multi"] > 0, SEEN


@pytest.mark.parametrize("M", [1, 5, 37, 200])
def test_direct_plan_is_untouched(small, M):
    """The kernel's own plan (M <= 256) has no cut table: K seams, the bits of the default build, for every grid."""
    op, op0, W = small
    if not op.cfg.direct_ok(M):
        pytest.skip("no direct plan at this tile height")
    inp = inputs.make_inputs(M, "uniform", weights=W, seed=4)
    for g in GS + [None]:
        y = op(inp.x, inp.topk_ids, inp.topk_w, g=g)
        y0 = op0(inp.x, inp.topk_ids, inp.topk_w, g=g)
        assert torch.equal(y.view(torch.int16), y0.view(torch.int16)) and op.status() == 0, (M, g)


@pytest.mark.parametrize("stall", [(3, 1, 300), (2, 0, 200), (8, 7, 500), (5, 4, 2000)], ids=lambda s: "stall%d-%d-%d" % s)
def test_liveness_with_delayed_workgroups(small_w, stall):
    """The ranks r mod m start `us` late: publishers behind their owners, owners behind their publishers; grids
    above the co-resident workgroups included.  Every owner's wait ends
    (an early flag depends on nothing), no deadline, the result is right."""
    W, packed = small_w
    for bm, ck in ((16, 2048), (64, 1024)):
        op = _op(W, packed, bm, ck, stall=stall, deadline_s=1.0)
        cuts = 0
        for routing, M in (("zipf", 700), ("uniform", 3000), ("huge", 1500)):
            inp = _inputs(routing, M, W)
            ref = inp.reference()
            for g in GS:
                y = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=torch.full((M, W.H), float("nan"), dtype=torch.bfloat16, device=DEV), direct=False)
                m = inputs.compare(y, ref)
                assert _close(m, M) and op.status() == 0 and op.retries == 0, (stall, bm, routing, M, g, m)
                nme, dev, host = _table(op, g)
                ZC.check_chain(nme, op.cfg.U, *dev)
                cuts += dev[2].count(1) + dev[2].count(3)
        assert cuts > 100
        del op
    torch.cuda.empty_cache()


def test_an_owner_that_waits(small_w):
    """Timestamp build with late workgroups: owners whose publisher started late measurably wait in front of their
    down projection (end of their gate / up .. end of the poll), and the result is right."""
    W, packed = small_w
    us = 3000
    op = _op(W, packed, 16, 1024, stall=(2, 1, us), ktime=True)
    M, g = 3000, 256
    inp = _inputs("uniform", M, W)
    y = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=torch.full((M, W.H), float("nan"), dtype=torch.bfloat16, device=DEV), direct=False)
    n = op.kt.decode()["ns"][:g] / 1e3
    nme, dev, host = _table(op, g)
    ge, cut, kinds, _ = dev
    waited = 0
    for bid in range(ge):
        w = xcd_rank(bid, ge, op.cfg.XCDS)
        own = [p for p in ZC.chain_pieces(w, ge, cut, kinds, op.cfg.U) if p[3] == 2]
        if own and w % 2 == 0:  # an owner that started on time ...
            if any(r % 2 == 1 for r in own[0][4]):  # ... with a publisher that started late
                assert n[bid, ktime.T_AUX1] - n[bid, ktime.T_AUX2] > us / 3, (bid, w, own, n[bid])
                waited += 1
    assert waited > 5
    m = inputs.compare(y, inp.reference())
    assert _close(m, M) and op.status() == 0 and op.retries == 0


@pytest.mark.parametrize("routing,M,BM", [("replay:prefill", 1024, 64), ("replay:prefill", 2048, 128), ("zipf", 1024, 64), ("huge", 320, 32)])
def test_dsv3_chain(routing, M, BM):
    """DeepSeek-V3 shape, real routing and the adversarial one: every g, table against the mirror, result against the
    reference (acceptance of tests/kernel/test_work_cut.py), bitwise repeatable; g = None (the production call)."""
    W = inputs.make_weights("dsv3", "mxfp4", seed=0)
    op = ZMoe(ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=BM, w_dtype="fp4", chain_on=True), packed=inputs.preshuffle_mxfp4(W))
    inp = inputs.make_inputs(M, "uniform" if routing == "huge" else routing, weights=W, seed=0)
    if routing == "huge":
        inp.topk_ids, inp.topk_w = _routing(routing, M, W.E, W.K, 5)
    ref = inp.reference()
    cuts = 0
    for g in GS + [None]:
        y = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=torch.full((M, W.H), float("nan"), dtype=torch.bfloat16, device=DEV), direct=False)
        nme, dev, host = _table(op, 256 if g is None else g)
        assert dev == tuple(host)
        ZC.check_chain(nme, op.cfg.U, *dev)
        cuts += dev[2].count(1)
        m = inputs.compare(y, ref)
        assert not m["nan"] and m["n_bad"] <= 100 and m["cos"] > 0.99999 and op.status() == 0, (routing, M, BM, g, m)
        y2 = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=torch.full((M, W.H), float("nan"), dtype=torch.bfloat16, device=DEV), direct=False)
        assert torch.equal(y.view(torch.int16), y2.view(torch.int16))
    assert cuts > 50 and op.retries == 0
    del op, W
    torch.cuda.empty_cache()
