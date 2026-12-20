"""hot_even: the rows of a hot expert evenly over its tiles (on by default where the build takes it).

In a build of the one-launch plan with tiles of 2 to 8 blocks, a call whose compute launch takes the aligned grid
lays row r of an expert with k >= 2 tiles as row r // k of its tile r % k.  Every other call and every other build
keeps the sorter's layout, word for word.  The bits of y are those of the base in every call.

    python -m pytest tests/kernel/test_hot_even.py
"""

import pytest
import torch

from support import inputs
from zmoe.kernel import cut as ZC
from zmoe.kernel import zmoe as Z
from zmoe.kernel.op import ZMoeOp
from zmoe.kernel.zmoe import ZMoe, ZMoeConfig
from test_lock_rule import _inp
from test_plan_one import detector

pytestmark = pytest.mark.gpu

DEV = "cuda"
GS = [None, 7, 64, 255, 256, 257]
_OPS = {}
inputs.SHAPES.setdefault("hot_small", (128, 8, 256, 2048))  # I 2048: 32 units a tile, the cost blocks of DeepSeek-V3 (hot_ok at 32 and 64 rows)


def _nan(M, H):
    return torch.full((M, H), float("nan"), dtype=torch.bfloat16, device=DEV)


def _kh(op):
    """lock_on: the hot ranks of the last plan (0: the rule kept the production plan)."""
    torch.cuda.synchronize()
    nv = op.num_valid if op.num_valid._base is None else op.num_valid._base
    return int(nv[ZC.LOCK_W].item())


def _mirror(op, ids, w, mask, g):
    """The buffers the last plan of a hot_even build left against the host mirror (kernel/cut.py hot_sorted), word for
    word -> (the call laid hot experts evenly, experts laid evenly, tiles)."""
    torch.cuda.synchronize()
    c = op.cfg
    M, K, E, BM = ids.shape[0], c.K, c.E, c.BM
    idl = ids.cpu().tolist()
    wb = w.cpu().view(torch.int32).tolist()
    cm = [1] * E if mask is None else [int(v != 0) for v in mask.cpu().tolist()]
    cnt = [0] * E
    for row in idl:
        for e in row:
            if 0 <= e < E and cm[e]:
                cnt[e] += 1
    nt = sum(-(-n // BM) for n in cnt)
    on = bool(op._hotp and ZC.hot_aligned(nt, c.CUS if g is None else g, 1 if g is None else 0, c.U, c.CUS, c.SEAM))
    assert on == bool(op._hotp and g is None and Z.grid_slices(nt, c.U, c.CUS, c.CUS, c.SEAM) > 0)
    sid, sw, se, pos, nme = ZC.hot_sorted(idl, wb, cm, BM, M, K, on)
    assert op.num_valid[:2].tolist() == [nt * BM, M], (op.num_valid[:2].tolist(), nt, M)
    assert op.sorted_ids[: nt * BM].cpu().tolist() == sid, "sorted ids"
    assert op.sorted_w[: nt * BM].cpu().view(torch.int32).tolist() == sw, "sorted weights"
    assert op.sorted_e[:nt].cpu().tolist() == se, "tile experts"
    rm = op.rmeta.cpu().tolist()
    assert all(rm[t * K + s] == p for (t, s), p in pos.items()), "route -> row table"
    assert op.sorter_blocks() == nme, "real 16-row blocks of every tile"
    hot = [e for e in range(E) if ZC.hot_even(cnt[e], BM, on)]
    for e in hot:  # the tiles of an evenly laid expert: rows within one of each other
        tr = ZC.hot_rows(cnt[e], BM, on)
        assert sum(tr) == cnt[e] and max(tr) - min(tr) <= 1 and len(tr) == -(-cnt[e] // BM)
    return on, len(hot), nt


def laid_evenly(b, ids, w, mask, g):
    """(hot_even is the default where the build can take it.)  For the tests that hold the one-launch
    plan's tables to the sorter's or to the lock mirror: did the last plan of build b lay hot experts evenly?
    True ONLY for a build that can (b._hotp), in a call at the rule's grid (g = None) whose tile count the grid rule
    aligns and that has an expert of several tiles, where a lock_on build's rule kept the production plan (its word
    Kh == 0) -- and then the buffers ARE the host mirror of the even layout, word for word (_mirror: row count, rows,
    weights, tile experts, route -> row table, real blocks of every tile): a wrong plan raises here.
    False: the call is not laid evenly; the caller's own check of the sorter's layout / the lock line applies unchanged
    (for a build that can lay, the sorter's layout was held to the mirror here as well)."""
    if not b._hotp or g is not None or (b.cfg.LOCK and _kh(b)):
        return False
    on, nhot, _ = _mirror(b, ids, w, mask, g)
    return bool(on and nhot)


def _same_plan(a, b):
    """The last plans of two builds left the same tables, word for word."""
    torch.cuda.synchronize()
    na = int(a.num_valid[0].item())
    nt = na // a.cfg.BM
    assert a.num_valid[:2].tolist() == b.num_valid[:2].tolist()
    assert torch.equal(a.sorted_ids[:na], b.sorted_ids[:na]) and torch.equal(a.sorted_w[:na].view(torch.int32), b.sorted_w[:na].view(torch.int32))
    assert torch.equal(a.sorted_e[:nt], b.sorted_e[:nt])
    ca, cb = a.cuts.cpu().tolist(), b.cuts.cpu().tolist()
    ge, g = ca[0], ca[1]
    two = 4 + g + 1
    assert ca[: 4 + ge + 1] == cb[: 4 + ge + 1] and ca[two : two + nt] == cb[two : two + nt], "cut table"


# ---------------------------------------------------------------------------------------------------- 1. host
def test_division_by_multiply_and_shift():
    for bm in (32, 64, 128):
        S = ZC.hot_shift(bm)
        for k in range(1, ZC.HOT_KMAX + 1):
            inv = ZC.hot_inv(k, S)
            for r in list(range(0, min(k * bm, 600) + 1)) + [k * bm - 1, k * bm, k * bm // 2, k * bm - k, k * bm - k + 1]:
                assert r * inv < 2**31 and ZC.hot_div(r, k, inv, S) == (r // k, r % k), (bm, k, r)
    for k in (2, 3, 5, 7, 16, 63, 127, 255):  # every row of the tallest expert
        S, inv = ZC.hot_shift(64), ZC.hot_inv(k, ZC.hot_shift(64))
        assert all(r * inv < 2**31 and ZC.hot_div(r, k, inv, S) == (r // k, r % k) for r in range(k * 64 + 1))
    for bm in (32, 64, 128):  # the table workgroup's quotient (no division): every count an expert of k tiles can have, and below
        for k in (1, 2, 3, 5, 7, 16, 63, 127, 255):
            assert all(ZC.hot_quot(c, k, bm) == c // k for c in range(k * bm + 1)), (bm, k)


def test_aligned_is_the_kernels_grid_rule():
    for U in (4, 8, 32):
        for g in (1, 2, 7, 64, 100, 128, 255, 256, 257, 300, 1000):
            for nt in range(0, 700):
                want = Z.grid_slices(nt, U, g, 256, 24) > 0
                assert bool(ZC.hot_aligned(nt, g, 1, U, 256, 24)) == want, (U, g, nt)
                assert not ZC.hot_aligned(nt, g, 0, U, 256, 24)


def test_layout():
    for bm in (32, 64, 128):
        for cnt in list(range(1, 6 * bm + 2)) + [16 * bm, 16 * bm + 1, 255 * bm, 255 * bm + 1, 300 * bm]:
            k = -(-cnt // bm)
            tr, tr0 = ZC.hot_rows(cnt, bm), ZC.hot_rows(cnt, bm, False)
            assert len(tr) == len(tr0) == k and sum(tr) == sum(tr0) == cnt and max(tr) <= bm
            assert tr0 == [bm] * (k - 1) + [cnt - bm * (k - 1)]
            if 2 <= k <= ZC.HOT_KMAX:
                assert max(tr) - min(tr) <= 1 and tr == sorted(tr, reverse=True)
                nb = [(x + 15) // 16 for x in tr]
                assert max(nb) - min(nb) <= 1 and (max(nb) == min(nb) or min(tr) % 16 == 0)  # equal blocks, but for a count that straddles a block
            else:
                assert tr == tr0
            seen = sorted(ZC.hot_pos(r, cnt, bm) for r in (range(cnt) if cnt <= 20 * bm else range(0, cnt, 97)))
            assert len(set(seen)) == len(seen) and all(p % bm < tr[p // bm] for p in seen)
            assert all(ZC.hot_pos(r, cnt, bm, False) == r for r in range(0, cnt, 13))
    assert ZC.hot_rows(66, 64) == [33, 33] and ZC.hot_rows(65, 64) == [33, 32] and ZC.hot_rows(148, 64) == [50, 49, 49] and ZC.hot_rows(64, 64) == [64]


# ---------------------------------------------------------------------------------------------------- 2. config
@pytest.mark.pins_default("hot_even")
def test_default_where_the_build_takes_it():
    """The field's default (None) resolves to ON where the build can lay hot experts evenly (HOT and
    kernel/cut.py hot_ok of the production cost model: the one-launch plan of the 32- and 64-row builds), to False
    elsewhere; hot_even=False (TAG_VALUES) is the build of the tag zmoe-r13c; the preset `fast` does not name it."""
    import dataclasses

    assert {f.name: f.default for f in dataclasses.fields(ZMoeConfig)}["hot_even"] is None and Z.TAG_VALUES["hot_even"] is False
    kw = dict(H=7168, I=2048, E=256, K=8)
    for dt in ("fp4", "bf16"):
        for bm in (16, 32, 64) + ((128,) if dt == "fp4" else ()):
            c, off, on = (ZMoeConfig(BM=bm, w_dtype=dt, **kw, **x) for x in ({}, dict(hot_even=False), dict(hot_even=True)))
            takes = bool(on.HOT and ZC.hot_ok(on.nm, on.U, ZC.model(on.H, on.bpe, on.nm)))
            assert takes == (bm in (32, 64)) and c.hot_even is takes and bool(c.HOT) is takes, (dt, bm)
            assert off.hot_even is False and not off.HOT and (c == on if takes else c == off), (dt, bm)  # the field says what the build is
            assert ZMoeConfig(BM=bm, w_dtype=dt, **kw, **Z.TAG_VALUES).hot_even is False
            f = ZMoeConfig(BM=bm, w_dtype=dt, fast=True, **kw)  # not a field of the preset: the default's value in every fast build
            assert f.hot_even is takes and "hot_even" not in f._fast_fields() and ZMoeConfig(BM=bm, w_dtype=dt, fast=True, hot_even=False, **kw).hot_even is False
            assert dataclasses.replace(c) == c and dataclasses.replace(c, hot_even=False) == off  # a copy names every field
    # where the build cannot take it the default is off: no one-launch plan, another plan tail, a cost model whose tiles are not near-equal
    fp = dict(kw, w_dtype="fp4")
    assert ZMoeConfig(BM=64, plan_one=False, **fp).hot_even is False and ZMoeConfig(BM=64, chain_on=True, **fp).hot_even is False and ZMoeConfig(BM=64, fit_on=True, **fp).hot_even is False
    assert ZMoeConfig(BM=64, lock_on=True, **fp).hot_even is True and ZMoeConfig(BM=64, **dict(fp, E=384)).hot_even is False  # (a workgroup per expert: E <= 256)
    assert ZMoeConfig(BM=64, **dict(fp, I=256)).hot_even is False and ZMoeConfig(BM=32, **dict(fp, I=256)).hot_even is True  # a TP8 shard: its 32-row build only


def test_builds_that_take_it():
    kw = dict(H=7168, I=2048, E=256, K=8)
    for dt in ("fp4", "bf16"):
        for bm in (16, 32, 64) + ((128,) if dt == "fp4" else ()):
            c = ZMoeConfig(BM=bm, w_dtype=dt, hot_even=True, **kw)
            m = ZC.model(c.H, c.bpe, c.nm)
            assert bool(c.HOT) == (bm >= 32) and bool(c.HOT and ZC.hot_ok(c.nm, c.U, m)) == (bm in (32, 64)), (dt, bm)
            assert not c.GAP or ZMoeConfig(BM=bm, w_dtype=dt, hot_even=False, **kw).GAP  # the compute kernel's switches are the base's
    assert not ZMoeConfig(BM=64, w_dtype="fp4", hot_even=True, plan_one=False, **kw).HOT  # the one-launch plan lays it
    for f in ("chain_on", "fit_on"):
        assert not ZMoeConfig(BM=64, w_dtype="fp4", hot_even=True, **dict(kw, **{f: True})).HOT, f
    assert ZMoeConfig(BM=64, w_dtype="fp4", hot_even=True, lock_on=True, **kw).HOT and ZMoeConfig(BM=64, w_dtype="fp4", hot_even=True, fast=True, **kw).HOT
    assert not ZC.hot_ok(4, 4, ZC.model(7168, 0.53125, 4))  # a TP8 shard (4 units a tile): tiles not near-equal, the base's plan


# ---------------------------------------------------------------------------------------------------- 3. device
@pytest.fixture(scope="module")
def small_w():
    return inputs.make_weights("hot_small", "mxfp4", seed=3)


@pytest.fixture(scope="module", params=[32, 64])
def duo(request, small_w):
    W = small_w
    kw = dict(H=W.H, I=W.I, E=W.E, K=W.K, BM=request.param, w_dtype="fp4")
    pk = inputs.preshuffle_mxfp4(W)
    detector(lambda: Z.compile_only(ZMoeConfig(hot_even=True, **kw), compute=False))
    hop, op = ZMoe(ZMoeConfig(hot_even=True, **kw), packed=pk), ZMoe(ZMoeConfig(hot_even=False, **kw), packed=pk)  # (the base by name: ZMOE_LEVERS=hot_even reaches every configuration)
    assert hop._hotp and hop.plan1 is not None and not op._hotp
    return hop, op, W


# (routing, M): hot experts of 2 .. 9 tiles; with g = None some take the aligned grid (one slice or several per tile), some have
# more tiles than workgroups or a tile count the grid rule does not align (129 .. 153 tiles)
CASES = [("zipf", 96), ("zipf", 256), ("zipf", 384), ("zipf", 640), ("zipf", 1024), ("uniform", 768), ("uniform", 1536), ("replay:prefill", 192), ("replay:prefill", 576),
         ("replay:prefill", 768), ("replay:prefill", 1024), ("replay:prefill", 2048), ("balanced", 256), ("huge", 400), ("two", 333), ("uniform", 5), ("uniform", 37)]  # fmt: skip
SEEN = {}


@pytest.mark.parametrize("routing,M", CASES)
def test_plan_and_result(duo, routing, M):
    hop, op, W = duo
    inp = _inp(W, routing, M)
    ref = inp.reference()
    n0 = hop.plan_ones
    for g in GS:
        y = hop(inp.x, inp.topk_ids, inp.topk_w, g=g, y=_nan(M, W.H), direct=False)
        on, nhot, nt = _mirror(hop, inp.topk_ids, inp.topk_w, None, g)
        m = inputs.compare(y, ref)
        assert not m["nan"] and m["n_bad"] <= 3 and m["cos"] > 0.99999 and hop.status() == 0, (routing, M, g, m)  # (M 2048: one element of 524,288 outside, in the flag-off build too)
        y0 = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=_nan(M, W.H), direct=False)
        assert torch.equal(y.view(torch.int16), y0.view(torch.int16)), ("the bits of the flag-off build", routing, M, g, on, nhot)
        if not (on and nhot):  # the sorter's layout: every table of the flag-off build
            _same_plan(hop, op)
        y2 = hop(inp.x, inp.topk_ids, inp.topk_w, g=g, y=_nan(M, W.H), direct=False)
        assert torch.equal(y.view(torch.int16), y2.view(torch.int16)), ("repeatable", routing, M, g)
        k = SEEN.setdefault(hop.cfg.BM, [0, 0, 0])
        k[0] += bool(on and nhot)
        k[1] += nhot if on else 0
        k[2] += 1
    assert hop.plan_ones == n0 + 2 * len(GS) and hop.plan_fallbacks == 0 and hop.retries == 0


def test_some_of_them_were_laid_evenly(duo):
    hop, _, _ = duo
    k = SEEN.get(hop.cfg.BM)
    if k is None or k[2] < len(CASES) * len(GS):
        pytest.skip("needs every case of test_plan_and_result")
    assert k[0] == 7 and k[1] >= 100, (hop.cfg.BM, k)  # calls that laid hot experts evenly (g = None: 7 of the 17 cases at either height), and those experts


# ---------------------------------------------------------------------------------------------------- 4. masks, one expert
@pytest.mark.parametrize("routing,M,nl", [("zipf", 1536, 96), ("replay:prefill", 2048, 100), ("zipf", 384, 64), ("uniform", 768, 16), ("zipf", 640, 40), ("replay:prefill", 768, 100), ("uniform", 1024, 1)])
def test_mask(duo, routing, M, nl):
    hop, op, W = duo
    inp = _inp(W, routing, M)
    mask = torch.zeros(W.E, dtype=torch.int32, device=DEV)
    if nl == 1:  # every token on ONE expert: M / BM tiles of it
        inp.topk_ids[:, 0] = 5
        for s in range(1, W.K):
            inp.topk_ids[:, s] = 5 + s
        mask[5] = 1
    else:
        mask[torch.randperm(W.E, generator=torch.Generator().manual_seed(nl))[:nl].to(DEV)] = 1
    laid = 0
    for g in (None, 64, 255):
        y = hop(inp.x, inp.topk_ids, inp.topk_w, g=g, y=_nan(M, W.H), expert_mask=mask, direct=False)
        on, nhot, nt = _mirror(hop, inp.topk_ids, inp.topk_w, mask, g)
        laid += bool(on and nhot)
        y0 = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=_nan(M, W.H), expert_mask=mask, direct=False)
        assert torch.equal(y.view(torch.int16), y0.view(torch.int16)) and hop.status() == 0, (routing, M, nl, g)
        y2 = hop(inp.x, inp.topk_ids, inp.topk_w, g=g, y=_nan(M, W.H), expert_mask=mask, direct=False)
        assert torch.equal(y.view(torch.int16), y2.view(torch.int16)), ("repeatable", routing, M, nl, g)
        if nl == 1:  # (only the routes of expert 5 count)
            assert nt == -(-M // hop.cfg.BM) and (not on or nhot == 1)
    assert laid == 1 or nl not in (64, 40, 1), (routing, M, nl, laid)  # g = None with these masks: hot experts on the aligned grid (one expert: 16 or 32 tiles of it, 16 or 8 slices each)


@pytest.mark.parametrize("tiles", [255, 256, 96])
def test_tallest_expert(small_w, tiles):
    """One expert of `tiles` 32-row tiles on the rule's grid: 255 tiles are laid evenly (kernel/cut.py HOT_KMAX: the top of
    the division by multiply and shift, on the device), 256 keep the sorter's layout; 96 tiles: laid, two slices a tile."""
    W = small_w
    kw = dict(H=W.H, I=W.I, E=W.E, K=W.K, BM=32, w_dtype="fp4")
    pk = inputs.preshuffle_mxfp4(W)
    hop, op = _OPS.setdefault("tall", (ZMoe(ZMoeConfig(hot_even=True, **kw), packed=pk), ZMoe(ZMoeConfig(hot_even=False, **kw), packed=pk)))
    M = tiles * 32 - (5 if tiles == 96 else 0)
    inp = _inp(W, "uniform", M)
    inp.topk_ids[:, 0] = 5
    for s in range(1, W.K):
        inp.topk_ids[:, s] = 5 + s
    mask = torch.zeros(W.E, dtype=torch.int32, device=DEV)
    mask[5] = 1
    y = hop(inp.x, inp.topk_ids, inp.topk_w, y=_nan(M, W.H), expert_mask=mask, direct=False)
    on, nhot, nt = _mirror(hop, inp.topk_ids, inp.topk_w, mask, None)
    assert on and nt == tiles and nhot == (tiles <= ZC.HOT_KMAX), (tiles, on, nhot, nt)
    y0 = op(inp.x, inp.topk_ids, inp.topk_w, y=_nan(M, W.H), expert_mask=mask, direct=False)
    assert torch.equal(y.view(torch.int16), y0.view(torch.int16)) and hop.status() == 0 and not bool(torch.isnan(y.float()).any()), tiles
    if not nhot:
        _same_plan(hop, op)


# ---------------------------------------------------------------------------------------------------- 5. another grid
def test_compute_at_another_grid_plans_again(duo):
    hop, op, W = duo
    M = 576
    inp = _inp(W, "replay:prefill", M)
    y0 = {g: op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=_nan(M, W.H), direct=False).clone() for g in (None, 255, 256)}
    for gp, gc in [(None, 255), (255, None), (256, None), (None, 256), (255, 256), (None, None)]:
        hop.plan(inp.topk_ids, inp.topk_w, None, gp)
        n0 = hop.plan_ones
        y = _nan(M, W.H)
        hop.compute(inp.x, y, gc)
        hop.finish()
        assert hop.plan_ones == n0 + (gp != gc), (gp, gc)  # the whole plan again, in one launch
        _mirror(hop, inp.topk_ids, inp.topk_w, None, gc)
        assert torch.equal(y.view(torch.int16), y0[gc].view(torch.int16)) and hop.status() == 0, (gp, gc)


# ---------------------------------------------------------------------------------------------------- 6. with lock_on
def test_with_the_lock_rule(small_w):
    W = small_w
    kw = dict(H=W.H, I=W.I, E=W.E, K=W.K, BM=64, w_dtype="fp4", lock_on=True)
    pk = inputs.preshuffle_mxfp4(W)
    detector(lambda: Z.compile_only(ZMoeConfig(hot_even=True, **kw), compute=False))
    hop, lop, op = ZMoe(ZMoeConfig(hot_even=True, **kw), packed=pk), ZMoe(ZMoeConfig(hot_even=False, **kw), packed=pk), ZMoe(ZMoeConfig(hot_even=False, **dict(kw, lock_on=False)), packed=pk)
    assert hop._hotp and hop.cfg.LOCK
    locked = laid = 0
    for routing, M in [("zipf", 1536), ("zipf", 640), ("replay:prefill", 576), ("replay:prefill", 1024), ("replay:prefill", 2048), ("zipf", 256), ("uniform", 768), ("two", 333)]:
        inp = _inp(W, routing, M)
        ref = inp.reference()
        for g in (None, 64, 255):
            y = hop(inp.x, inp.topk_ids, inp.topk_w, g=g, y=_nan(M, W.H), direct=False)
            kh = _kh(hop)
            m = inputs.compare(y, ref)
            assert not m["nan"] and m["n_bad"] <= 3 and m["cos"] > 0.99999 and hop.status() == 0, (routing, M, g, m)
            y1 = lop(inp.x, inp.topk_ids, inp.topk_w, g=g, y=_nan(M, W.H), direct=False)
            assert _kh(lop) == kh, "the rule's decision is the lock build's"
            assert torch.equal(y.view(torch.int16), y1.view(torch.int16)), ("the bits of the lock_on build", routing, M, g, kh)
            if kh:  # the rule locks: its line, word for word
                locked += 1
                _same_plan(hop, lop)
            else:  # the production plan: the hot layout where the call is aligned; the bits of the default build
                on, nhot, _ = _mirror(hop, inp.topk_ids, inp.topk_w, None, g)
                laid += bool(on and nhot)
                y0 = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=_nan(M, W.H), direct=False)
                assert torch.equal(y.view(torch.int16), y0.view(torch.int16)), (routing, M, g)
    assert locked >= 2 and laid >= 2, (locked, laid)


# ---------------------------------------------------------------------------------------------------- 7. fallback
def test_fallback_is_the_sorters_layout(small_w):
    W = small_w
    kw = dict(H=W.H, I=W.I, E=W.E, K=W.K, BM=64, w_dtype="fp4")
    pk = inputs.preshuffle_mxfp4(W)
    hop, op = ZMoe(ZMoeConfig(hot_even=True, **kw), packed=pk), ZMoe(ZMoeConfig(hot_even=False, **kw), packed=pk)
    M = 768
    inp = _inp(W, "replay:prefill", M)
    y0 = op(inp.x, inp.topk_ids, inp.topk_w, y=_nan(M, W.H), direct=False)
    y = hop(inp.x, inp.topk_ids, inp.topk_w, y=_nan(M, W.H), direct=False)
    on, nhot, _ = _mirror(hop, inp.topk_ids, inp.topk_w, None, None)
    assert on and nhot and torch.equal(y.view(torch.int16), y0.view(torch.int16))
    dead = {}
    detector(lambda: dead.setdefault("fn", Z.compile_plan_tail(hop.cfg, hop.cost, one=True, p1dead=0.0))._compile_only(*([0] * 11), 1, 1, 0, 1, 0, 1, torch.cuda.current_stream()))
    hop.plan1 = dead["fn"]  # every flag wait gives up at once
    for k in (1, 2):
        y = hop(inp.x, inp.topk_ids, inp.topk_w, y=_nan(M, W.H), direct=False)
        assert hop.status() == 0 and hop.plan_fallbacks == k
        _same_plan(hop, op)  # planned again by the sorter's kernels: the sorter's layout
        assert torch.equal(y.view(torch.int16), y0.view(torch.int16))


# ---------------------------------------------------------------------------------------------------- 8. skew
@pytest.mark.parametrize("mask", [1, 14, 5, 10])
def test_skew(small_w, mask):
    """Wavefront skew behind every barrier of the one-launch plan and behind its scan: the same plan, the same y."""
    W = small_w
    pk = inputs.preshuffle_mxfp4(W)
    for bm, lock in ((64, False), (32, False), (64, True)):
        kw = dict(H=W.H, I=W.I, E=W.E, K=W.K, BM=bm, w_dtype="fp4", lock_on=lock)
        sk, op = ZMoe(ZMoeConfig(hot_even=True, **kw), packed=pk), ZMoe(ZMoeConfig(hot_even=False, **dict(kw, lock_on=False)), packed=pk)
        skewed = {}
        detector(lambda: skewed.setdefault("fn", Z.compile_plan_tail(sk.cfg, sk.cost, one=True, p1skew=(mask, 5)))._compile_only(*([0] * 11), 1, 1, 0, 1, 0, 1, torch.cuda.current_stream()))
        sk.plan1 = skewed["fn"]
        laid = 0
        for routing, M in [("replay:prefill", 768), ("zipf", 640), ("two", 333)]:
            inp = _inp(W, routing, M)
            y0 = op(inp.x, inp.topk_ids, inp.topk_w, y=_nan(M, W.H), direct=False)
            for _ in range(3):
                y = sk(inp.x, inp.topk_ids, inp.topk_w, y=_nan(M, W.H), direct=False)
                if not (lock and _kh(sk)):
                    on, nhot, _ = _mirror(sk, inp.topk_ids, inp.topk_w, None, None)
                    laid += bool(on and nhot)
                assert torch.equal(y.view(torch.int16), y0.view(torch.int16)) and sk.status() == 0, (bm, lock, routing, M, mask)
        assert laid == 6 and sk.plan_fallbacks == 0, (bm, lock, mask, laid)  # (replay 768 and zipf 640 are laid at both heights; "two" 333 is not aligned)


# ---------------------------------------------------------------------------------------------------- 9. DeepSeek-V3
@pytest.fixture(scope="module")
def dsv3():
    W = inputs.make_weights("dsv3", "mxfp4", seed=0)
    pk = inputs.preshuffle_mxfp4(W)
    kw = dict(H=W.H, I=W.I, E=W.E, K=W.K, w_dtype="fp4")
    for bm in (32, 64):
        detector(lambda: Z.compile_only(ZMoeConfig(hot_even=True, BM=bm, **kw), compute=False))
    return ZMoeOp(packed=pk, hot_even=True, **kw), ZMoeOp(packed=pk, hot_even=False, **kw), W


@pytest.mark.parametrize("M", [512, 576, 640, 768, 896, 1024, 1536])
def test_dsv3(dsv3, M):
    hop, op, W = dsv3
    inp = inputs.make_inputs(M, "replay:prefill", weights=W, seed=1)
    ref = inp.reference()
    b = hop.build_for(M)
    assert b._hotp == (M <= 1024) and b.cfg.BM == (32 if M == 512 else 64 if M <= 1024 else 128)
    laid = 0
    for g in (None, 255, 257):
        y = hop(inp.x, inp.topk_ids, inp.topk_w, g=g, y=_nan(M, W.H))
        m = inputs.compare(y, ref)
        assert not m["nan"] and m["n_bad"] <= 100 and m["cos"] > 0.99999 and hop.status() == 0, (M, g, m)
        on, nhot, nt = _mirror(b, inp.topk_ids, inp.topk_w, None, g) if b._hotp else (False, 0, 0)
        laid += bool(on and nhot)
        y0 = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=_nan(M, W.H))
        assert torch.equal(y.view(torch.int16), y0.view(torch.int16)), ("the bits of the default op", M, g, on, nhot)
        if not (on and nhot):
            _same_plan(b, op.build_for(M))
    assert hop.plan_fallbacks == 0 and hop.retries == 0
    assert laid == (1 if M <= 896 else 0), (M, laid)  # g = None: hot experts on the aligned grid at M 512 (32 rows; 239 tiles) and M 576 - 896 (64 rows; 207 - 238 tiles); M 1024: 269 tiles
