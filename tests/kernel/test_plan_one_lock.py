"""Tests of plan_one and lock_on in one configuration.

A build with row pieces (tile heights of 32 rows and up) plans in one launch with the lock rule inside.  Its
buffers are those of the lock sorter and the lock tail, word for word, so y has the bits of the build with
lock_on alone.  A 16-row build has no row pieces and plans with plan_one alone.

    python -m pytest tests/kernel/test_plan_one_lock.py
"""

import pytest
import torch

from support import inputs
from zmoe.kernel import cut as ZC
from zmoe.kernel import zmoe as Z
from zmoe.kernel.op import ZMoeOp
from zmoe.kernel.zmoe import ZMoe, ZMoeConfig
from support.lockchk import lock_compare
from test_lock_rule import _inp
from test_plan_one import detector

pytestmark = pytest.mark.gpu

DEV = "cuda"
GS = [1, 2, 7, 64, 255, 256, 257]
inputs.SHAPES.setdefault("lock_small", (128, 8, 256, 512))


def _nan(M, H):
    return torch.full((M, H), float("nan"), dtype=torch.bfloat16, device=DEV)


def _same_tables(a, b):
    """Every table the last plans of two builds left is the same, word for word (a: one launch; b: the lock path)."""
    torch.cuda.synchronize()
    na = int(a.num_valid[0].item())
    va, vb = (x.num_valid._base if x.num_valid._base is not None else x.num_valid for x in (a, b))
    assert va[: ZC.LOCK_W + ZC.LOCK_WORDS].tolist() == vb[: ZC.LOCK_W + ZC.LOCK_WORDS].tolist(), "row count and rule words"
    nt = na // a.cfg.BM
    assert torch.equal(a.sorted_ids[:na], b.sorted_ids[:na]) and torch.equal(a.sorted_w[:na].view(torch.int32), b.sorted_w[:na].view(torch.int32))
    assert torch.equal(a.sorted_e[:nt], b.sorted_e[:nt])
    ca, cb = a.cuts.cpu().tolist(), b.cuts.cpu().tolist()
    ge, g = ca[0], ca[1]
    assert ca[: 4 + ge + 1] == cb[: 4 + ge + 1], (ca[:8], cb[:8])
    two = 4 + g + 1
    assert ca[two : two + nt] == cb[two : two + nt]
    ids = a.sorted_ids[:na].long()
    real = (ids & 0xFFFFFF) < int(a.num_valid[1].item())  # the route -> row table at every real row's route
    route = ((ids & 0xFFFFFF) * a.cfg.K + (ids >> 24))[real]
    assert torch.equal(a.rmeta[route], b.rmeta[route]) and torch.equal(a.rmeta[route].long(), torch.nonzero(real).flatten())


def test_rule_config():
    kw = dict(H=7168, I=2048, E=256, K=8, w_dtype="fp4")
    for bm in (16, 32, 64, 128):
        both = ZMoeConfig(BM=bm, plan_one=True, lock_on=True, **kw)
        assert bool(both.LOCK) == (bm >= 32) and both.P1, bm
        assert ZMoeConfig(BM=bm, plan_one=True, lock_on=False, **kw).P1 and not ZMoeConfig(BM=bm, plan_one=True, lock_on=False, **kw).LOCK
        lk = ZMoeConfig(BM=bm, lock_on=True, plan_one=False, **kw)
        assert bool(lk.LOCK) == (bm >= 32) and not lk.P1
        d = ZMoeConfig(BM=bm, plan_one=False, lock_on=False, **kw)
        assert not d.P1 and not d.LOCK and d.plan_one is False and d.lock_on is False
        assert ZMoeConfig(BM=bm, lock_on=False, **kw).P1 and not ZMoeConfig(BM=bm, lock_on=False, **kw).LOCK  # plan_one is on by default
        assert not both.GAP  # the compute kernel is the default build's


@pytest.mark.pins_default("lock_on")
def test_rule_config_default():
    """The lines of test_rule_config that leave lock_on to its default (off): as they were before the field was named there."""
    kw = dict(H=7168, I=2048, E=256, K=8, w_dtype="fp4")
    for bm in (16, 32, 64, 128):
        assert ZMoeConfig(BM=bm, plan_one=True, **kw).P1 and not ZMoeConfig(BM=bm, plan_one=True, **kw).LOCK
        d = ZMoeConfig(BM=bm, plan_one=False, **kw)
        assert not d.P1 and not d.LOCK and d.plan_one is False and d.lock_on is False
        assert ZMoeConfig(BM=bm, **kw).P1 and not ZMoeConfig(BM=bm, **kw).LOCK  # plan_one is on by default


@pytest.fixture(scope="module")
def small_w():
    return inputs.make_weights("lock_small", "mxfp4", seed=3)


@pytest.fixture(scope="module", params=[32, 64, 128])
def duo(request, small_w):
    W = small_w
    kw = dict(H=W.H, I=W.I, E=W.E, K=W.K, BM=request.param, w_dtype="fp4")
    pk = inputs.preshuffle_mxfp4(W)
    detector(lambda: Z.compile_only(ZMoeConfig(lock_on=True, plan_one=True, **kw), compute=False))
    return ZMoe(ZMoeConfig(lock_on=True, plan_one=True, **kw), packed=pk), ZMoe(ZMoeConfig(lock_on=True, plan_one=False, **kw), packed=pk), W


CASES = [("zipf", 96), ("zipf", 256), ("zipf", 384), ("zipf", 1024), ("zipf", 1536), ("uniform", 768), ("uniform", 1536), ("replay:prefill", 192), ("replay:prefill", 256),
         ("replay:prefill", 2048), ("replay:prefill", 3072), ("balanced", 256), ("huge", 400), ("two", 333), ("uniform", 5), ("uniform", 37)]  # fmt: skip
SEEN = {}


@pytest.mark.parametrize("routing,M", CASES)
def test_one_launch_lock_plan(duo, routing, M):
    bop, lop, W = duo
    assert bop.plan1 is not None and bop.cfg.LOCK and bop.cfg.P1
    inp = _inp(W, routing, M)
    ref = inp.reference()
    n0 = bop.plan_ones
    for g in GS:
        y = bop(inp.x, inp.topk_ids, inp.topk_w, g=g, y=_nan(M, W.H), direct=False)
        r = lock_compare(bop, inp.topk_ids, inp.topk_w, None, g)  # the host mirror, word for word
        m = inputs.compare(y, ref)
        assert not m["nan"] and m["n_bad"] == 0 and bop.status() == 0, (routing, M, g, m)
        y1 = lop(inp.x, inp.topk_ids, inp.topk_w, g=g, y=_nan(M, W.H), direct=False)
        _same_tables(bop, lop)
        assert torch.equal(y.view(torch.int16), y1.view(torch.int16)), (routing, M, g)
        SEEN[bop.cfg.BM] = SEEN.get(bop.cfg.BM, 0) + (r["kh"] > 0)
    assert bop.plan_ones == n0 + len(GS) and bop.plan_fallbacks == 0 and bop.retries == 0
    # compute() at another grid than the plan's: the whole plan again (the row pieces depend on the grid), in one launch
    g, g2 = 64, 255
    bop._buffers(M, g2)
    y2 = _nan(M, W.H)
    bop.plan(inp.topk_ids, inp.topk_w, g=g)
    bop.compute(inp.x, y2, g2)
    bop.finish()
    lock_compare(bop, inp.topk_ids, inp.topk_w, None, g2)
    m = inputs.compare(y2, ref)
    assert not m["nan"] and m["n_bad"] == 0 and bop.plan_ones == n0 + len(GS) + 2, (routing, M, m)


def test_some_of_them_locked(duo):
    assert SEEN.get(duo[0].cfg.BM, 0) >= 3, SEEN


@pytest.mark.parametrize("routing,M,nl", [("zipf", 1536, 96), ("replay:prefill", 2048, 100), ("zipf", 384, 64), ("uniform", 768, 16)])
def test_mask(duo, routing, M, nl):
    bop, lop, W = duo
    inp = _inp(W, routing, M)
    mask = torch.zeros(W.E, dtype=torch.int32, device=DEV)
    mask[torch.randperm(W.E, generator=torch.Generator().manual_seed(nl))[:nl].to(DEV)] = 1
    n0 = bop.plan_ones
    for g in (64, 255, 256):
        y = bop(inp.x, inp.topk_ids, inp.topk_w, g=g, y=_nan(M, W.H), expert_mask=mask, direct=False)
        lock_compare(bop, inp.topk_ids, inp.topk_w, mask, g)
        y1 = lop(inp.x, inp.topk_ids, inp.topk_w, g=g, y=_nan(M, W.H), expert_mask=mask, direct=False)
        _same_tables(bop, lop)
        assert torch.equal(y.view(torch.int16), y1.view(torch.int16)) and bop.status() == 0, (routing, M, nl, g)
    assert bop.plan_ones == n0 + 3


def test_rule_off_on_the_host_is_the_lock_path(duo):
    bop, lop, W = duo
    inp = _inp(W, "zipf", 1536)
    n0 = bop.plan_ones
    ZMoe.lock_rule = False
    try:
        y = bop(inp.x, inp.topk_ids, inp.topk_w, g=256, y=_nan(1536, W.H), direct=False)
        r = lock_compare(bop, inp.topk_ids, inp.topk_w, None, 256, rule=False)
        y1 = lop(inp.x, inp.topk_ids, inp.topk_w, g=256, y=_nan(1536, W.H), direct=False)
    finally:
        ZMoe.lock_rule = True
    assert r["kh"] == 0 and bop.plan_ones == n0 and torch.equal(y.view(torch.int16), y1.view(torch.int16))


def test_fallback_is_the_lock_path(small_w):
    W = small_w
    kw = dict(H=W.H, I=W.I, E=W.E, K=W.K, BM=64, w_dtype="fp4")
    pk = inputs.preshuffle_mxfp4(W)
    bop, lop = ZMoe(ZMoeConfig(lock_on=True, plan_one=True, **kw), packed=pk), ZMoe(ZMoeConfig(lock_on=True, plan_one=False, **kw), packed=pk)
    inp = _inp(W, "zipf", 1536)
    y1 = lop(inp.x, inp.topk_ids, inp.topk_w, g=256, y=_nan(1536, W.H), direct=False)
    dead = {}
    detector(lambda: dead.setdefault("fn", Z.compile_plan_tail(bop.cfg, bop.cost, one=True, p1dead=0.0))._compile_only(*([0] * 11), 1, 1, 0, 1, 0, 1, torch.cuda.current_stream()))
    bop.plan1 = dead["fn"]  # every flag wait gives up at once
    for k in (1, 2):
        y = bop(inp.x, inp.topk_ids, inp.topk_w, g=256, y=_nan(1536, W.H), direct=False)
        r = lock_compare(bop, inp.topk_ids, inp.topk_w, None, 256)
        assert bop.status() == 0 and bop.plan_fallbacks == k and r["kh"] > 0
        assert torch.equal(y.view(torch.int16), y1.view(torch.int16)), "the call planned again by the lock path's kernels"


@pytest.mark.parametrize("mask", [1, 14, 5, 10])
def test_skew(small_w, mask):
    """Wavefront skew behind every barrier of the rule's scans and of the cut table inside the one launch."""
    W = small_w
    pk = inputs.preshuffle_mxfp4(W)
    for bm in (64, 128):
        kw = dict(H=W.H, I=W.I, E=W.E, K=W.K, BM=bm, w_dtype="fp4", lock_on=True)
        detector(lambda: Z.compile_only(ZMoeConfig(plan_one=True, wskew=(mask, 5, ("L",)), **kw), compute=False))
        ref_op, sk = ZMoe(ZMoeConfig(plan_one=False, **kw), packed=pk), ZMoe(ZMoeConfig(plan_one=True, wskew=(mask, 5, ("L",)), **kw), packed=pk)
        locked = 0
        for routing, M, g in [("zipf", 1536, 256), ("replay:prefill", 2048, 255), ("zipf", 384, 64), ("uniform", 768, 257)]:
            inp = _inp(W, routing, M)
            y0 = ref_op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=_nan(M, W.H), direct=False)
            for _ in range(3):
                y = sk(inp.x, inp.topk_ids, inp.topk_w, g=g, y=_nan(M, W.H), direct=False)
                r = lock_compare(sk, inp.topk_ids, inp.topk_w, None, g)
                assert torch.equal(y.view(torch.int16), y0.view(torch.int16)) and sk.status() == 0, (bm, routing, M, g, mask)
            locked += r["kh"] > 0
        assert locked >= 1 and sk.plan_ones == 12 and sk.plan_fallbacks == 0, (bm, mask)


def test_bm16_is_plan_one(small_w):
    W = small_w
    kw = dict(H=W.H, I=W.I, E=W.E, K=W.K, BM=16, w_dtype="fp4")
    pk = inputs.preshuffle_mxfp4(W)
    detector(lambda: Z.compile_only(ZMoeConfig(lock_on=True, plan_one=True, **kw), compute=False))
    bop, op = ZMoe(ZMoeConfig(lock_on=True, plan_one=True, **kw), packed=pk), ZMoe(ZMoeConfig(plan_one=False, **kw), packed=pk)
    assert bop.plan1 is not None and not bop.cfg.LOCK
    n = 0
    for routing, M in (("zipf", 384), ("uniform", 768), ("replay:prefill", 1024)):
        inp = _inp(W, routing, M)
        for g in (64, 256):
            y = bop(inp.x, inp.topk_ids, inp.topk_w, g=g, y=_nan(M, W.H), direct=False)
            y0 = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=_nan(M, W.H), direct=False)
            assert torch.equal(y.view(torch.int16), y0.view(torch.int16)) and bop.status() == 0, (routing, M, g)
            n += 1
    assert bop.plan_ones == n and bop.plan_fallbacks == 0


_DSV3 = {}


@pytest.fixture(scope="module")
def dsv3():
    W = inputs.make_weights("dsv3", "mxfp4", seed=0)
    pk = inputs.preshuffle_mxfp4(W)
    kw = dict(H=W.H, I=W.I, E=W.E, K=W.K, w_dtype="fp4")
    for bm in (64, 128):
        detector(lambda: Z.compile_only(ZMoeConfig(lock_on=True, plan_one=True, BM=bm, **kw), compute=False))
        detector(lambda: Z.compile_only(ZMoeConfig(lock_on=True, plan_one=True, hot_even=False, BM=bm, **kw), compute=False))
    # the one-launch lock plan with the sorter's layout (hot_even=False: every assertion of this file as it was) and the
    # lock path; _DSV3: the same plan in the DEFAULT layout (hot experts evenly where the rule keeps
    # the production plan in a call on the aligned grid), for test_dsv3
    _DSV3["default"] = ZMoeOp(packed=pk, lock_on=True, plan_one=True, **kw)
    return ZMoeOp(packed=pk, lock_on=True, plan_one=True, hot_even=False, **kw), ZMoeOp(packed=pk, lock_on=True, plan_one=False, **kw), W


@pytest.mark.parametrize("M", [512, 1024, 1536, 2048, 4096])
def test_dsv3(dsv3, M):
    bop, lop, W = dsv3
    inp = inputs.make_inputs(M, "replay:prefill", weights=W, seed=1)
    ref = inp.reference()
    b, l_ = bop.build_for(M), lop.build_for(M)
    locked, n0 = 0, b.plan_ones
    gs = [7, 255, 256, 257, None]
    for g in gs:
        y = bop(inp.x, inp.topk_ids, inp.topk_w, g=g, y=_nan(M, W.H))
        r = lock_compare(b, inp.topk_ids, inp.topk_w, None, 256 if g is None else g)
        locked += r["kh"] > 0
        m = inputs.compare(y, ref)
        assert not m["nan"] and m["n_bad"] <= 100 and m["cos"] > 0.99999 and bop.status() == 0, (M, g, m)
        y1 = lop(inp.x, inp.topk_ids, inp.topk_w, g=g, y=_nan(M, W.H))
        _same_tables(b, l_)
        assert torch.equal(y.view(torch.int16), y1.view(torch.int16)), (M, g)
    assert b.plan_ones == n0 + len(gs) and bop.plan_fallbacks == 0 and bop.retries == 0
    assert locked >= 3 or M in (512, 4096), (M, locked)  # the rule locks at M 1024 - 2048 (g = 255, 256, 257, None)
    # The DEFAULT layout of the same plan (hot_even on where the build can take it: the 32- and
    # 64-row builds).  The same bits of y in every call; the same tables word for word wherever the call is not laid
    # evenly; where it is (the rule keeps the production plan, g = None, the aligned grid): the host mirror of the even
    # layout word for word (tests/kernel/test_hot_even.py laid_evenly).
    from test_hot_even import laid_evenly

    dop = _DSV3["default"]
    d = dop.build_for(M)
    assert d.cfg.LOCK and d.cfg.P1 and d._hotp == (M <= 1024) and not b._hotp
    laid, lockd, n0 = 0, 0, d.plan_ones
    for g in gs:
        y = dop(inp.x, inp.topk_ids, inp.topk_w, g=g, y=_nan(M, W.H))
        if laid_evenly(d, inp.topk_ids, inp.topk_w, None, g):
            laid += 1
            y1 = lop(inp.x, inp.topk_ids, inp.topk_w, g=g, y=_nan(M, W.H))
        else:
            lockd += lock_compare(d, inp.topk_ids, inp.topk_w, None, 256 if g is None else g)["kh"] > 0
            y1 = lop(inp.x, inp.topk_ids, inp.topk_w, g=g, y=_nan(M, W.H))
            _same_tables(d, l_)
        assert torch.equal(y.view(torch.int16), y1.view(torch.int16)) and dop.status() == 0, ("default layout", M, g)
    assert d.plan_ones == n0 + len(gs) and dop.plan_fallbacks == 0 and dop.retries == 0
    assert lockd == locked and laid == (1 if M == 512 else 0), (M, laid, lockd, locked)  # M 512: 239 tiles of 32 rows, the rule keeps, g = None
