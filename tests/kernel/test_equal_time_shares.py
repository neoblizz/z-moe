"""Equal-time shares (ZMoeConfig.bal_on, bal_fb; off by default; zmoe/kernel/cut.py bal_*).

Host: the weighted table has the properties of the chain seams for any grid and any factors.  Device: the table
equals the host mirror and y matches the reference.  The tests of this file share counters and run in one
process.

    python -m pytest tests/kernel/test_equal_time_shares.py
"""

import random

import pytest
import torch

from support import inputs
from zmoe.kernel import cut as ZC
from zmoe.kernel.zmoe import CUT_HDR, TW_SH, ZMoe, ZMoeConfig, cut_tw

pytestmark = pytest.mark.gpu

DEV = "cuda"
GS = [1, 2, 3, 7, 64, 255, 256, 257, 1000]
inputs.SHAPES.setdefault("cut_small", (16, 4, 256, 512))  # E, K, H, I: 8 units per tile
inputs.SHAPES.setdefault("bal_small", (16, 4, 1408, 512))  # ... and 11 column passes per down projection (H / 128 = 11)
FSETS = [[2048] * 8, [1950, 2150, 2048, 2100, 1990, 2048, 2200, 1900], [2300, 1800, 2048, 2048, 1700, 2400, 2048, 2100], [2048, 2048, 2048, 2048, 2048, 2048, 2048, 2500]]


def _close(m, M):
    return not m["nan"] and m["cos"] > 0.99999 and m["n_bad"] <= (0 if M <= 700 else 100)


def test_off_by_default():
    c = ZMoeConfig(H=256, I=512, E=16, K=4)
    assert c.bal_on is False and c.bal_fb is False
    with pytest.raises(AssertionError):
        ZMoeConfig(H=256, I=512, E=16, K=4, bal_on=True)  # needs chain_on


def test_host_properties():
    rnd = random.Random(5)
    applied = cuts = 0
    for _ in range(4000):
        nm, U = rnd.choice([1, 2, 4, 8]), rnd.choice([1, 2, 4, 8, 32])
        nt = rnd.randint(1, rnd.choice([3, 20, 400]))
        nme = [rnd.randint(1, nm) for _ in range(nt)]
        if rnd.random() < 0.3:
            nme = [nme[0]] * nt
        g = rnd.choice(GS + [nt, max(1, nt // 2), 2 * nt])
        m = ZC.model(7168, 0.53125, nm).but(chain_k=rnd.choice([1024, 1024, 700, 2048]), dshare=rnd.choice([379, 379, 150, 800]))
        phi = [rnd.randint(1200, 2900) for _ in range(8)] if rnd.random() < 0.8 else [2048] * 8
        ge, cut, kinds, tw, r0, wok = ZC.bal_table(nme, U, g, m, phi)
        assert ge == ZC.cut_table(nme, U, g, m)[0] or ZC.flat_rule(nt, U, g, sum(ZC.cost_blocks(n, U, m) for n in nme), max(ZC.cost_blocks(n, U, m) for n in nme), m.flat)
        ZC.check_chain(nme, U, ge, cut, kinds, tw)
        assert 0 <= r0 < 8 and (r0 == 0 or (wok and ge % 8 == 0 and g <= 256))
        applied += wok
        cuts += kinds.count(1)
        q = rnd.choice([1, 2, 7, 11, 14])
        t2 = ZC.bal_table(nme, U, g, m, phi, ncp=lambda n: q)  # column seams
        ZC.check_bal(nme, U, *t2[:4], lambda n: q)
        SEENH[0] += sum(k > ZC.COL_K0 for k in t2[2])
        if phi == [2048] * 8 or not wok:  # equal factors: the ideal cuts are w C / ge
            C = sum(ZC.cost_blocks(n, U, m) for n in nme)
            Xc, Xl = ZC.bal_x([2048] * 8, C, ge, wok)
            assert all(ZC.bal_pos(w, Xc, Xl, C, ge) == w * C for w in range(ge + 1))
            assert all(ZC.bal_inv(q, Xc, Xl, C, ge) == ZC.cdiv(q, max(C, 1)) for q in range(0, ge * C + 1, max(1, ge * C // 97)))
    assert applied > 1000 and cuts > 5000 and SEENH[0] > 5000


SEENH = [0]


def test_one_tile_per_rank_gets_its_share():
    """256 equal tiles on 256 ranks: the model work of rank w is phi[XCD of w] / mean within one unit of gate / up
    (the granule), every rank owns exactly one down projection, the published parts are the partial sums."""
    m = ZC.model(7168, 0.53125, 8)
    rnd = random.Random(2)
    nme, U = [8] * 256, 32
    c, d = ZC.cost_blocks(8, U, m), ZC.lump_blocks(8, U, m)
    for _ in range(200):
        phi = [rnd.randint(1900, 2200) for _ in range(8)]
        ge, cut, kinds, tw, r0, wok = ZC.bal_table(nme, U, 256, m, phi)
        assert ge == 256 and wok
        wk = ZC.bal_work(nme, U, ge, cut, kinds, m)
        S = sum(phi)
        for w in range(ge):
            assert abs(wk[w] / c - 8 * phi[(w + r0) % 8] / S) <= (c - d) / U / c + 1e-9, (phi, w)
            assert sum(1 for p in ZC.chain_pieces(w, ge, cut, kinds, U) if p[3] in (0, 2)) == 1
        # column seams: no unit moves; the model work is the share within one column pass of the lump
        ge, cut, kinds, tw, r0, wok = ZC.bal_table(nme, U, 256, m, phi, ncp=lambda n: 14)
        assert all(cut[w] == w * U for w in range(ge + 1)) and all(k == 0 or k > ZC.COL_K0 for k in kinds)
        wk = ZC.bal_work(nme, U, ge, cut, kinds, m, lambda n: 14)
        assert all(abs(wk[w] / c - 8 * phi[(w + r0) % 8] / S) <= d / 14 / c + 1e-9 for w in range(ge))


def _table(op, g, phi=None):
    torch.cuda.synchronize()
    nme = op.tile_blocks()
    c = op.cuts.cpu().tolist()
    ge = c[0]
    assert c[1] == g and c[2] & 16
    cw = c[CUT_HDR : CUT_HDR + ge + 1]
    tw = [(c[cut_tw(g) + t] & ((1 << TW_SH) - 1), c[cut_tw(g) + t] >> TW_SH) for t in range(len(nme))]
    dev = (ge, [x & ((1 << ZC.CM_SH) - 1) for x in cw], [(x >> ZC.CM_SH) & 15 for x in cw], tw, (c[2] >> 5) & 7)
    host = ZC.bal_table(nme, op.cfg.U, g, op.cost, op.factors() if phi is None else phi, ncp=op.cfg.ncp if op.cfg.bal_col else None)
    ZC.check_bal(nme, op.cfg.U, *dev[:4], op.cfg.ncp)
    return nme, dev, host[:5]


@pytest.fixture(scope="module")
def small_w():
    W = inputs.make_weights("cut_small", "mxfp4", seed=3)
    return W, inputs.preshuffle_mxfp4(W)


@pytest.fixture(scope="module")
def col_w():
    W = inputs.make_weights("bal_small", "mxfp4", seed=3)
    return W, inputs.preshuffle_mxfp4(W)


@pytest.fixture(scope="module", params=[(16, 0), (32, 0), (64, 0), (128, 0), (16, 1), (64, 1), (128, 1)], ids=lambda p: f"bm{p[0]}" + ("-col" if p[1] else ""))
def small(request, small_w, col_w):
    bm, col = request.param
    W, packed = col_w if col else small_w
    kw = dict(H=W.H, I=W.I, E=W.E, K=W.K, BM=bm, w_dtype="fp4")
    SEEN.update(chain=0, kseam=0, rot=0, col=0)
    return ZMoe(ZMoeConfig(chain_on=True, bal_on=True, bal_col=bool(col), **kw), packed=packed), ZMoe(ZMoeConfig(**kw), packed=packed), W


SEEN = dict(chain=0, kseam=0, rot=0, col=0)
CASES = [("uniform", 300), ("zipf", 700), ("balanced", 512), ("uniform", 3000), ("balanced", 2048)]


@pytest.mark.parametrize("routing,M", CASES)
def test_device_table_and_result(small, routing, M):
    op, _, W = small
    inp = inputs.make_inputs(M, routing, weights=W, seed=11)
    ref = inp.reference()
    U = op.cfg.U
    for fi, phi in enumerate(FSETS):
        op.set_factors(phi)
        for g in GS:
            y = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=torch.full((M, W.H), float("nan"), dtype=torch.bfloat16, device=DEV), direct=False)
            nme, dev, host = _table(op, g)
            assert dev == tuple(host), (routing, M, g, phi, nme)
            ge, cut, kinds, _, r0 = dev
            SEEN["chain"] += kinds.count(1)
            SEEN["col"] += sum(k > ZC.COL_K0 for k in kinds)
            SEEN["kseam"] += sum(1 for w in range(1, ge) if cut[w] % U and not kinds[w])
            SEEN["rot"] += r0 != 0
            m = inputs.compare(y, ref)
            assert _close(m, M) and op.status() == 0, (routing, M, g, phi, m)
            if fi < 2:
                y2 = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=torch.full((M, W.H), float("nan"), dtype=torch.bfloat16, device=DEV), direct=False)
                assert torch.equal(y.view(torch.int16), y2.view(torch.int16)), (routing, M, g)
    assert op.retries == 0


def test_every_case_ran(small):
    assert SEEN["chain"] > 200 and SEEN["rot"] > 0, SEEN
    assert not small[0].cfg.bal_col or SEEN["col"] > 200, SEEN


@pytest.mark.parametrize("M", [1, 5, 37, 200])
def test_direct_plan_is_untouched(small, M):
    op, op0, W = small
    if not op.cfg.direct_ok(M):
        pytest.skip("no direct plan at this tile height")
    op.set_factors(FSETS[1])
    inp = inputs.make_inputs(M, "uniform", weights=W, seed=4)
    for g in GS + [None]:
        y = op(inp.x, inp.topk_ids, inp.topk_w, g=g)
        y0 = op0(inp.x, inp.topk_ids, inp.topk_w, g=g)
        assert torch.equal(y.view(torch.int16), y0.view(torch.int16)) and op.status() == 0, (M, g)


@pytest.mark.parametrize("col", [0, 1], ids=["units", "col"])
def test_feedback_words_and_state(small_w, col_w, col):
    """bal_fb: busy words of the working launch ids, cleared by the next plan; the factors only move with the busy
    words of a launch of the same grid; the table equals the mirror of the factors the plan left; results right."""
    W, packed = col_w if col else small_w
    op = ZMoe(ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=32, w_dtype="fp4", chain_on=True, bal_on=True, bal_fb=True, bal_col=bool(col)), packed=packed)
    M = 3000
    inp = inputs.make_inputs(M, "uniform", weights=W, seed=11)
    ref = inp.reference()
    y = torch.empty((M, W.H), dtype=torch.bfloat16, device=DEV)
    op.bal[ZC.BAL_DEAD] = 0  # every difference moves a factor
    seen_move = 0
    for i, g in enumerate([256, 256, 256, 64, 64, 256, 256, 257, 257, 1000, 1000, 7, 7, 256]):
        before = op.factors() if i else [ZC.BAL_SC] * 8
        upd0 = int(op.bal[ZC.BAL_UPD].item()) if i else 0
        op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=y, direct=False)
        nme, dev, host = _table(op, g)
        assert dev == tuple(host), (i, g)
        assert _close(inputs.compare(y, ref), M) and op.status() == 0, (i, g)
        ge = dev[0]
        bw = op.busy_words(g)
        assert all(b > 0 for b in bw[:ge]) and not any(bw[ge:]), (i, g, ge)
        after, upd = op.factors(), int(op.bal[ZC.BAL_UPD].item())
        assert int(op.bal[ZC.BAL_G].item()) == g
        first_of_grid = i == 0 or g != [256, 256, 256, 64, 64, 256, 256, 257, 257, 1000, 1000, 7, 7, 256][i - 1]
        if first_of_grid or g < 8:  # no busy words of this grid (or an XCD without a worker): the factors stay
            assert after == before and upd == upd0, (i, g)
        else:
            seen_move += upd > upd0
    assert seen_move >= 3
    # a plan with no launch behind it: the words were cleared, nothing moves
    op.plan(inp.topk_ids, inp.topk_w, g=256)
    f1 = op.factors()
    op.plan(inp.topk_ids, inp.topk_w, g=256)
    assert op.factors() == f1 and not any(op.busy_words(256))
    del op
    torch.cuda.empty_cache()


@pytest.mark.parametrize("stall", [(3, 1, 300), (8, 7, 500), (5, 4, 2000)], ids=lambda s: "stall%d-%d-%d" % s)
def test_liveness_with_delayed_workgroups(small_w, col_w, stall):
    for bm, col in ((16, 0), (64, 0), (32, 1)):
        W, packed = col_w if col else small_w
        op = ZMoe(ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=bm, w_dtype="fp4", chain_on=True, bal_on=True, bal_col=bool(col), stall=stall, deadline_s=1.0), packed=packed)
        op.set_factors(FSETS[2])
        cuts = 0
        for routing, M in (("zipf", 700), ("uniform", 3000), ("balanced", 2048)):
            inp = inputs.make_inputs(M, routing, weights=W, seed=11)
            ref = inp.reference()
            for g in GS:
                y = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=torch.full((M, W.H), float("nan"), dtype=torch.bfloat16, device=DEV), direct=False)
                m = inputs.compare(y, ref)
                assert _close(m, M) and op.status() == 0 and op.retries == 0, (stall, bm, routing, M, g, m)
                nme, dev, host = _table(op, g)
                cuts += dev[2].count(1) + dev[2].count(3) + sum(k > ZC.COL_K0 for k in dev[2])
        assert cuts > 100
        del op
    torch.cuda.empty_cache()


@pytest.mark.parametrize("routing,M,BM,col", [("balanced", 4096, 128, 0), ("uniform", 2048, 128, 0), ("replay:prefill", 1024, 64, 0), ("balanced", 4096, 128, 1), ("uniform", 2048, 128, 1), ("replay:prefill", 1024, 64, 1)])
def test_dsv3_bal(routing, M, BM, col):
    """DeepSeek-V3 shape: every g and g = None, table against the mirror, result against the reference (acceptance of
    tests/kernel/test_chain_seams.py), bitwise repeatable; at 4,096 balanced tokens every rank owns one down
    projection."""
    W = inputs.make_weights("dsv3", "mxfp4", seed=0)
    op = ZMoe(ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=BM, w_dtype="fp4", chain_on=True, bal_on=True, bal_col=bool(col)), packed=inputs.preshuffle_mxfp4(W))
    op.set_factors([2000, 2100, 2048, 2090, 1990, 2060, 2110, 1985])
    inp = inputs.make_inputs(M, routing, weights=W, seed=0)
    ref = inp.reference()
    for g in GS + [None]:
        y = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=torch.full((M, W.H), float("nan"), dtype=torch.bfloat16, device=DEV), direct=False)
        gg = 256 if g is None else g
        nme, dev, host = _table(op, gg)
        assert dev == tuple(host)
        m = inputs.compare(y, ref)
        assert not m["nan"] and m["n_bad"] <= 100 and m["cos"] > 0.99999 and op.status() == 0, (routing, M, BM, g, m)
        y2 = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=torch.full((M, W.H), float("nan"), dtype=torch.bfloat16, device=DEV), direct=False)
        assert torch.equal(y.view(torch.int16), y2.view(torch.int16))
        if routing == "balanced" and gg == 256:
            ge, cut, kinds, _, r0 = dev
            if col:  # no gate / up pass is broken: every rank all the units of its tile; the cuts are column seams
                assert ge == 256 and all(cut[w] == w * op.cfg.U for w in range(ge + 1)) and sum(k > ZC.COL_K0 for k in kinds) > 150
            else:
                assert ge == 256 and kinds.count(1) > 150
                assert all(sum(1 for p in ZC.chain_pieces(w, ge, cut, kinds, op.cfg.U) if p[3] in (0, 2)) == 1 for w in range(ge))
    assert op.retries == 0
    del op, W
    torch.cuda.empty_cache()
