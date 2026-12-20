"""Tile heights fitted to the grid on the device (ZMoeConfig.fit_on, off by default).

Token plan: a build of height 32 or more lays the experts in 16-row tiles when those fit the grid, else in tiles
of its own height.  Every case runs against the fp64 reference for grids on both sides of the tile count.  The
tests of this file share counters and run in one process.

    python -m pytest tests/kernel/test_fitted_tile_height.py
"""

import pytest
import torch

from support import inputs
from zmoe.kernel import cut as ZC
from zmoe.kernel import op as ZO
from zmoe.kernel import zmoe as Z
from test_work_cut import CASES, _routing
from test_decode_plans import nan_y
from test_any_grid import GS, routed, verify
from test_mxfp4_weights import make_op


pytestmark = pytest.mark.gpu

def counts(inp, E):
    return torch.bincount(inp.topk_ids.flatten().long().clamp(0, E - 1), minlength=E).tolist()


def regime(cnt, BM, g):
    return "low" if sum((c + 15) // 16 for c in cnt) <= g else "tall"


def test_fit_is_off_by_default():
    assert not Z.ZMoeConfig(H=256, I=512, E=8, K=2, BM=32, w_dtype="fp4").fit
    assert Z.ZMoeConfig(H=256, I=512, E=8, K=2, BM=32, w_dtype="fp4", fit_on=True).fit
    c16 = Z.ZMoeConfig(H=256, I=512, E=8, K=2, BM=16, w_dtype="fp4", fit_on=True)
    assert not c16.fit and c16.lay(1) == (c16.XB, c16.NFC)  # one height only: the plain BM 16 build


def test_fit_tiles_mirror():
    cnt = [16, 17, 0, 33, 20, 5, 64, 31]  # 15 tiles of 16 rows, 9 of 32
    assert len(Z.fit_tiles(cnt, 32, 15)) == 15 and len(Z.fit_tiles(cnt, 32, 300)) == 15  # 16-row tiles fit
    assert Z.fit_tiles(cnt, 32, 15)[:5] == [(0, 16), (1, 16), (1, 1), (3, 16), (3, 16)]
    assert Z.fit_tiles(cnt, 32, 14) == [(0, 16), (1, 17), (3, 32), (3, 1), (4, 20), (5, 5), (6, 32), (6, 32), (7, 31)]  # one too many
    for g in range(1, 20):
        assert sum(r for _, r in Z.fit_tiles(cnt, 32, g)) == sum(cnt)


@pytest.fixture(scope="module", params=[("w4_small", 32), ("dec_k8", 32), ("dec_k8", 64)])
def fit(request):
    name, bm = request.param
    W = inputs.make_weights(name, "mxfp4", seed=1)
    op = make_op(W, bm, fit_on=True)
    assert op.cfg.fit
    return op, W


SEEN = set()


@pytest.mark.parametrize("g", GS + [None])
@pytest.mark.parametrize("routing,M", [("uniform", 5), ("uniform", 40), ("zipf", 60), ("uniform", 100), ("zipf", 150), ("one-expert", 70), ("uniform", 256), ("zipf", 256), ("empty", 200)])
def test_fit_token_plan(fit, routing, M, g):
    op, W = fit
    if op.cfg.direct_ok(M) != 2:
        pytest.skip("route plan")
    for seed in (1, 2):
        inp = routed(W, routing, M, seed)
        y = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H), direct=True)
        verify(op, inp, y)
        assert op.status() == 0
        SEEN.add(regime(counts(inp, W.E), op.cfg.BM, op.cfg.CUS if g is None else g))
    assert op.fallbacks == 0


@pytest.mark.parametrize("routing,M", [("uniform", 100), ("zipf", 150), ("uniform", 256), ("zipf", 256), ("uniform", 40)])
def test_fit_token_plan_at_the_edge(fit, routing, M):
    """Grids of the 16-row tile count + 1 .. - 4 (the height changes there) and of the BM-row tile count +- 1."""
    op, W = fit
    inp = routed(W, routing, M, 3)
    cnt = counts(inp, W.E)
    n16, nb = sum((c + 15) // 16 for c in cnt), sum((c + op.cfg.BM - 1) // op.cfg.BM for c in cnt)
    for g in sorted({n16 + 1, n16, n16 - 1, n16 - 2, n16 - 3, n16 - 4, nb + 1, nb, nb - 1} - {0, -1, -2, -3}):
        y = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H), direct=True)
        verify(op, inp, y)
        assert op.status() == 0 and op.fallbacks == 0
        SEEN.add(regime(cnt, op.cfg.BM, g))


def test_fit_regimes_all_seen():
    assert SEEN == {"low", "tall"}, SEEN


def test_fit_sorter_plan_and_route_plan_unchanged(fit):
    """The other plans of a fit build: against the reference."""
    op, W = fit
    for M, g in ((3, None), (100, 64), (100, None), (600, None), (600, 7)):
        inp = routed(W, "uniform", M, 1)
        y = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H), direct=M == 3)
        verify(op, inp, y)
        assert op.status() == 0


# ------------------------------------------------------------------------------------------- sorter plan
def test_fit_split_mirror():
    n16 = [4, 1, 3, 8, 2]  # BM 128 tiles: 18 sub-tiles of 16 rows, 10 of 32, 6 of 64, 5 tiles
    assert Z.fit_split(n16, 8, 18) == (0, [1] * 18)
    assert Z.fit_split(n16, 8, 17) == (1, [2, 2, 1, 2, 1, 2, 2, 2, 2, 2]) and Z.fit_split(n16, 8, 10)[0] == 1
    assert Z.fit_split(n16, 8, 9) == (2, [4, 1, 3, 4, 4, 2]) and Z.fit_split(n16, 8, 6)[0] == 2
    assert Z.fit_split(n16, 8, 5) == (3, n16) and Z.fit_split(n16, 8, 1) == (3, n16)
    assert Z.fit_split([2, 1], 2, 2) == (1, [2, 1]) and Z.fit_split([2, 1], 2, 3) == (0, [1, 1, 1])


def _table(op, g):
    """The plan tail's tables of a fit build as written, and the host mirror from the same sorted rows:
    (level, sub-tile blocks, ge, cut, tw per sub-tile, first 16-row block per sub-tile)."""
    torch.cuda.synchronize()
    c, nm = op.cuts.cpu().tolist(), op.cfg.nm
    n16 = op.sorter_blocks()
    lv, nme = Z.fit_split(n16, nm, g)
    ge = c[0]
    assert c[1] == g
    S, two = nm >> lv, Z.cut_tw(g)
    slots = [(t, j) for t, n in enumerate(n16) for j in range(0, n, 1 << lv)]
    rt = [(c[two + 2 * (t * S + (j >> lv))], c[two + 2 * (t * S + (j >> lv)) + 1]) for t, j in slots]
    tlt = two + 2 * len(n16) * S
    dev = ((c[2] >> 4) & 15, c[2] >> 8, [x >> 24 for x in c[tlt : tlt + len(nme)]], ge, c[Z.CUT_HDR : Z.CUT_HDR + ge + 1],
           [(x & ((1 << Z.TW_SH) - 1), x >> Z.TW_SH) for _, x in rt], [x for x, _ in rt], [x & 0xFFFFFF for x in c[tlt : tlt + len(nme)]])
    hge, hcut, htw = ZC.cut_table(nme, op.cfg.U, g, op.cut_model(lv))
    host = (lv, len(nme), nme, hge, hcut, htw, list(range(len(nme))), [t * nm + j for t, j in slots])
    return nme, dev, host


@pytest.fixture(scope="module", params=[32, 64, 128])
def sfit(request):
    W = inputs.make_weights("cut_small", "mxfp4", seed=3)
    op = make_op(W, request.param, fit_on=True)
    assert op.cfg.fit
    return op, W


LEVELS = set()


@pytest.mark.parametrize("routing,M", CASES)
def test_fit_sorter_table_and_result(sfit, routing, M):
    """Sorter plan of a fit build: the device tables equal the host mirror, the cut covers every unit once, the result
    is the reference's; for grids below, at and above the sub-tile count of every level."""
    op, W = sfit
    if routing in ("huge", "two"):
        inp = inputs.make_inputs(M, "uniform", weights=W, seed=11)
        inp.topk_ids, inp.topk_w = _routing(routing, M, W.E, W.K, 5)
    else:
        inp = inputs.make_inputs(M, routing, weights=W, seed=11)
    ref = inp.reference()
    op._buffers(M, 1003)
    op.plan(inp.topk_ids, inp.topk_w, g=1)
    n16 = op.sorter_blocks()
    edge = {sum((n + (1 << l) - 1) >> l for n in n16) + d for l in range(op.cfg.LVT + 1) for d in (-1, 0, 1)}
    for g in sorted({g_ for g_ in set(GS) | {1000} | edge if g_ >= 1}) + [None]:
        y = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H), direct=False)
        gg = op.cfg.CUS if g is None else g
        nme, dev, host = _table(op, gg)
        assert dev == host, (routing, M, g, nme)
        ZC.check_table(nme, op.cfg.U, *dev[3:6])
        LEVELS.add((op.cfg.BM, dev[0]))
        m = inputs.compare(y, ref)
        assert not m["nan"] and m["n_bad"] == 0 and op.status() == 0, (routing, M, g, m)
    # the table is remade when compute() runs at another grid than the plan
    y2 = nan_y(M, W.H)
    op.plan(inp.topk_ids, inp.topk_w, g=64)
    op.compute(inp.x, y2, 67)
    op.finish()
    _, dev, host = _table(op, 67)
    m = inputs.compare(y2, ref)
    assert dev == host and not m["nan"] and m["n_bad"] == 0, (routing, M, m)
    assert op.retries == 0


def test_fit_levels_all_seen():
    assert LEVELS == {(bm, l) for bm in (32, 64, 128) for l in range(bm.bit_length() - 4)}, LEVELS


def test_fit_cost_model_and_layout():
    """Two layouts per fit build: its own for the tiles above half its height; for the shorter ones the
    layout and the passes of the build of half its height (at least BM 32)."""
    kw = dict(H=7168, I=2048, E=256, K=8, w_dtype="fp4")
    plain = {bm: Z.ZMoeConfig(BM=bm, **kw) for bm in (16, 32, 64, 128)}
    c = Z.ZMoeConfig(BM=128, fit_on=True, **kw)
    assert [c.lay(n) for n in (1, 2, 3, 4, 5, 8)] == [(16384, 14)] * 4 + [(32768, 10)] * 2
    for bm, low in ((128, 64), (64, 32), (32, 32)):
        f, s_, o_ = Z.ZMoeConfig(BM=bm, fit_on=True, **kw), plain[low], plain[bm]
        for n in range(1, bm // 16 + 1):
            ref = s_ if n <= low // 16 else o_  # the plain build whose sweeps a tile of n blocks gets
            assert f.lay(n) == (ref.XB, ref.NFC) and f.g_slots(n) == ref.g_slots(n) and f.nbd(n) == ref.nbd(n), (bm, n)
        assert f.lds_bytes == max(o_.lds_bytes, s_.lds_bytes) <= Z.LDS_LIMIT
    # a 16-row tile in the BM 32 / 64 fit builds: the passes of the BM 16 build (the layout of BM 32: same ring)
    for bm in (32, 64):
        f = Z.ZMoeConfig(BM=bm, fit_on=True, **kw)
        assert f.lay(1)[1] == plain[16].NFC and f.g_slots(1) == plain[16].g_slots(1) and f.nbd(1) == plain[16].nbd(1)
    d = plain[128]
    assert [d.lay(n) for n in (1, 4, 8)] == [(d.XB, d.NFC)] * 3 and c.lds_bytes == d.lds_bytes == Z.LDS_LIMIT


def test_fit_excludes_chain_seams():
    """fit_on and chain_on are exclusive for now (the fit plan tail makes no chain cuts): the config says so."""
    kw = dict(H=256, I=512, E=8, K=2, BM=32, w_dtype="fp4")
    with pytest.raises(AssertionError, match="exclusive"):
        Z.ZMoeConfig(fit_on=True, chain_on=True, **kw)
    assert Z.ZMoeConfig(fit_on=True, pass_cut=True, ksplit_on=True, slab_q15=True, **kw).fit  # the other levers combine


@pytest.mark.parametrize("BM,M", [(32, 40000), (128, 140000)])
def test_fit_many_tiles(BM, M):
    """More sorter tiles than the first fit plan tail could count (it kept the block counts of 4096 tiles in LDS and
    16-bit sub-tile counts: an assert from M 61440 at BM 128 on DeepSeek-V3).  The counts are 32 bit now: any M the
    plain build takes; every tile at the build's height (the sub-tiles cannot fit the grid)."""
    W = inputs.make_weights("toy", "mxfp4", seed=2)
    op = make_op(W, BM, fit_on=True)
    assert M * W.K // BM + W.E > 4096
    inp = inputs.make_inputs(M, "uniform", weights=W, seed=3)
    y = op(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(M, W.H))
    torch.cuda.synchronize()
    c = op.cuts.cpu().tolist()
    n16 = op.sorter_blocks()
    assert (c[2] >> 4) & 15 == op.cfg.LVT and c[2] >> 8 == len(n16) > 256
    # against the plain build of the same height (same tiles, same cut, same model at the build's own height): the same
    # bits (and so the same few bf16 rounding ties of h outside the tolerance at this many tokens)
    ref = inp.reference()
    plain = make_op(W, BM)
    yp = plain(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(M, W.H))
    m, mp = inputs.compare(y, ref), inputs.compare(yp, ref)
    print(f"fit_many_tiles BM {BM} M {M}: tiles {len(n16)} n_bad fit {m['n_bad']} plain {mp['n_bad']} bit-equal {torch.equal(y.view(torch.int16), yp.view(torch.int16))}")
    assert torch.equal(y.view(torch.int16), yp.view(torch.int16)) and not m["nan"] and m["n_bad"] == mp["n_bad"] and m["cos"] > 0.99999, (m, mp)
    assert op.status() == 0 and op.retries == 0


@pytest.mark.parametrize("fmt", ["slab_q15", "slab_f16"])
@pytest.mark.parametrize("BM", [32, 64, 128])
def test_fit_with_half_precision_slab(BM, fmt):
    """fit_on with the pair-packed slab: slabs of sub-tiles have the stride of their height in both formats."""
    W = inputs.make_weights("cut_small", "mxfp4", seed=3)
    op = make_op(W, BM, fit_on=True, **{fmt: True})
    for routing, M in (("uniform", 37), ("zipf", 150), ("uniform", 300), ("balanced", 256), ("zipf", 700)):
        inp = inputs.make_inputs(M, routing, weights=W, seed=11)
        ref = inp.reference()
        op._buffers(M, 1003)
        op.plan(inp.topk_ids, inp.topk_w, g=1)
        n16 = op.sorter_blocks()
        edge = {sum((n + (1 << l) - 1) >> l for n in n16) + d for l in range(op.cfg.LVT + 1) for d in (0, 1)}
        for g in sorted(edge | {7, 256}) + [None]:
            y = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H), direct=False)
            m = inputs.compare(y, ref)
            ok = m["n_bad"] == 0 if fmt == "slab_q15" else m["n_bad"] <= max(3, y.numel() // 10000) and m["rel_rms"] < 1.8e-3
            assert not m["nan"] and ok and op.status() == 0, (BM, fmt, routing, M, g, m)
    assert op.retries == 0 and op.wide_fallbacks == 0


@pytest.mark.parametrize("M", [40, 200, 256])
def test_fit_token_plan_with_pass_cut_and_mask(M):
    """The token plan of a fit build next to two later additions: the pass-aligned cut and the masked direct plan."""
    inputs.SHAPES.setdefault("dec_k8", (64, 8, 256, 512))
    W = inputs.make_weights("dec_k8", "mxfp4", seed=1)
    op = make_op(W, 32, fit_on=True, pass_cut=True)
    inp = inputs.make_inputs(M, "uniform", weights=W, seed=7)
    mask = torch.ones(W.E, dtype=torch.int32, device=inp.topk_ids.device)
    mask[[0, 5, 17, 40]] = 0
    for mk in (None, mask):
        w = inp.topk_w if mk is None else inp.topk_w * mk[inp.topk_ids.long()].float()
        ref = inputs.reference(inp.x, inp.topk_ids, w, W.W1, W.W2)
        cnt = torch.bincount(inp.topk_ids.flatten().long()[(w.flatten() != 0) | (mk is None)], minlength=W.E).tolist()
        t16 = sum((c + 15) // 16 for c in cnt)
        for g in sorted({1, 7, 64, t16 - 1, t16, t16 + 1, 256, 257}) + [None]:
            y = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H), expert_mask=mk, direct=True)
            m = inputs.compare(y, ref)
            assert not m["nan"] and m["n_bad"] == 0 and op.status() == 0, (M, mk is not None, g, m)
    assert op.fallbacks == 0 and op.retries == 0


def test_fit_op_rule():
    kw = dict(H=256, I=512, E=256, K=8, w_dtype="fp4", packed=(None,) * 4)
    plain, fit = ZO.ZMoeOp(**kw), ZO.ZMoeOp(fit_on=True, **kw)
    assert [plain.tile_height(M) for M in (1, 33, 34, 256, 257, 1024, 4096)] == [16, 16, 16, 16, 32, 64, 128]  # unchanged
    ms = (1, 16, 33, 34, 64, 256, 257, 300, 384, 409, 410, 512, 513, 768, 819, 820, 1024, 4096)
    # token plan: BM 32 from the M whose 16-row tiles can exceed the grid; sorter plan (default, fit_num 4): the plain
    # rule's height (the device only goes down from it)
    assert [fit.tile_height(M) for M in ms] == [16, 16, 16, 32, 32, 32, 32, 32, 32, 32, 32, 32, 64, 64, 64, 64, 64, 128]
    assert [fit.tile_height(M) for M in ms if M > 256] == [plain.tile_height(M) for M in ms if M > 256] and fit.fit_num == 4
    # fit_num 5: one height above only where the rule is within a quarter of its bound; 8: always one height above
    h5 = ZO.ZMoeOp(fit_on=True, fit_num=5, **kw)
    assert [h5.tile_height(M) for M in ms] == [16, 16, 16, 32, 32, 32, 32, 32, 32, 32, 64, 64, 64, 64, 64, 128, 128, 128]
    up = ZO.ZMoeOp(fit_on=True, fit_num=8, **kw)
    assert [up.tile_height(M) for M in ms] == [16, 16, 16, 32, 32, 32, 64, 64, 64, 64, 64, 64, 128, 128, 128, 128, 128, 128]
    assert ZO.ZMoeOp(fit_on=True, H=256, I=512, E=64, K=8, w_dtype="bf16").tile_height(4096) == 64  # bf16 weights stop at 64


@pytest.mark.parametrize("routing,M", [("uniform", 40), ("zipf", 256), ("uniform", 300), ("zipf", 700), ("balanced", 256)])
def test_fit_op(routing, M):
    """ZMoeOp(fit_on=True): the build it picks, both plans, against the reference; the default op is unchanged."""
    W = inputs.make_weights("cut_small", "mxfp4", seed=3)
    op = ZO.ZMoeOp(W.H, W.I, W.E, W.K, w_dtype="fp4", packed=inputs.preshuffle_mxfp4(W), fit_on=True)
    inp = inputs.make_inputs(M, routing, weights=W, seed=5)
    ref = inp.reference()
    for g in (None, 64, 257):
        y = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H))
        m = inputs.compare(y, ref)
        assert not m["nan"] and m["n_bad"] == 0 and op.status() == 0 and op.retries == 0, (routing, M, g, m)
    assert op._last.cfg.BM == op.tile_height(M) and op._last.cfg.fit == (op._last.cfg.BM > 16)


@pytest.mark.parametrize("BM", [32, 64])
@pytest.mark.parametrize("w_dtype", ["bf16", "mxfp4"])
def test_fit_expert_mask(BM, w_dtype):
    """An expert mask on a fit build (sorter plan, local -> global expert ids): against the masked formula; stale
    entries of an unmasked call before every masked one."""
    inputs.SHAPES.setdefault("fix_mask", (16, 4, 1024, 256))
    W = inputs.make_weights("fix_mask", w_dtype, seed=77)
    op = make_op(W, BM, fit_on=True)
    for M in (53, 300):
        inp = inputs.make_inputs(M, "uniform", weights=W, seed=5)
        ids, w = inp.topk_ids.clone(), inp.topk_w
        ids[3] = torch.tensor([1, 4, 5, 11], dtype=torch.int32, device=ids.device)
        for off in ([1, 4, 5, 11], [0, 2, 3, 15], [], list(range(1, 16))):
            mask = torch.ones(W.E, dtype=torch.int32, device=ids.device)
            mask[off] = 0
            ref = inputs.reference(inp.x, ids, w * mask[ids.long()].float(), W.W1, W.W2)
            for g in (1, 7, 64, 256, 257, None):
                op(inp.x, ids, w, g=g)
                y = op(inp.x, ids, w, g=g, y=nan_y(M, W.H), expert_mask=mask)
                m = inputs.compare(y, ref)
                assert not m["nan"] and m["n_bad"] == 0 and m["cos"] > 0.9999 and op.status() == 0, (BM, M, off, g, m)
    assert op.retries == 0
