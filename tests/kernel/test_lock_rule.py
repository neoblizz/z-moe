"""Lock-step row pieces planned on the device (ZMoeConfig.lock_on, off by default; part of `fast`).

  1. Host: the integer rule (zmoe/kernel/cut.py lock_table) gives pieces of whole 16-row blocks within one block of
     each other, every unit once and the right writers of every tile; it equals the float planner of
     support/float_planner.py.
  2. Device: the plan equals the host mirror word for word (support/lockchk.py), and y matches the reference.
  3. With the rule off the plan is the default one.
  4. The plan kernels with wavefronts delayed behind their barriers give the same plan; the control
     test_skew_finds_a_missing_barrier shows that the same delay catches a build without one barrier.

    python -m pytest tests/kernel/test_lock_rule.py
"""

import ast
import os
import random

import numpy as np
import pytest
import torch

from support import inputs
from zmoe.kernel import cut as ZC
from zmoe.kernel.op import ZMoeOp
from zmoe.kernel.zmoe import ZMoe, ZMoeConfig
from support.lockchk import lock_compare

pytestmark = pytest.mark.gpu

DEV = "cuda"
GS = [1, 2, 7, 64, 255, 256, 257]
inputs.SHAPES.setdefault("lock_small", (128, 8, 256, 512))  # E, K, H, I: 8 units per tile
HERE = os.path.dirname(os.path.abspath(__file__))


def _hand():
    """make_plan / hybrid_plan of support/float_planner.py (a float planner on the host), taken from its source."""
    src = open(os.path.join(HERE, "support", "float_planner.py")).read()
    keep = [n for n in ast.parse(src).body if (isinstance(n, ast.FunctionDef) and n.name in ("hybrid_plan", "make_plan", "split_rows", "lists_plan"))
            or (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in ("KAPS", "RHO"))]  # fmt: skip
    ns = dict(ZC=ZC, np=np)
    exec(compile(ast.Module(body=keep, type_ignores=[]), "float_planner.py", "exec"), ns)
    return ns


def _check_plan(cnt, U, nm, g, m):
    r = ZC.lock_table(cnt, U, nm, g, m)
    ZC.check_table(r["nme"], U, r["ge"], r["cut"], r["tw"])
    kh = r["kh"]
    assert kh == sum(r["k"]) and (kh == 0) == (r["sel"] < 0) and 0 <= kh < max(g, 1)
    per = {}
    for e, rows in r["tiles"]:
        assert 1 <= rows <= 16 * nm
        per.setdefault(e, []).append(rows)
    assert all(sum(per.get(e, [])) == n for e, n in enumerate(cnt)), "every row of every expert in exactly one tile"
    for t, (e, rows) in enumerate(r["tiles"]):
        assert (t < kh) == (r["k"][e] > 0)
    for e, k in enumerate(r["k"]):
        if k:
            bl = [(x + 15) // 16 for x in per[e]]
            assert len(bl) == k >= 2 and max(bl) - min(bl) <= 1 and bl == sorted(bl, reverse=True) and all(x % 16 == 0 for x in per[e][:-1])
    if kh:
        assert r["cut"][: kh + 1] == [t * U for t in range(kh + 1)] and r["tw"][:kh] == [(t, 1) for t in range(kh)]
        assert all(wf >= kh for wf, _ in r["tw"][kh:]) and r["hdr"][2] & 2 == 0  # the cold line behind the hot ranks; no aligned grid
        N, D = 50 * r["cc"] * kh, r["hc"] * (g - kh)
        lo, _, hi = ZC.lock_window(m)
        assert lo * D <= N <= hi * D and not r["keep"]
    return r


def _counts(rnd, nm, g, E):
    """Row counts for the host test: a skewed draw whose mean share is between less than a block and more than a full
    tile.  Either every expert has rows (locks at grids of 64 and more) or about as many experts as ranks do (locks
    at small grids too; most of these keep the production plan: near-equal tiles, no more than the ranks)."""
    if rnd.random() < 0.5:
        A, blocks = E, g * nm * rnd.uniform(0.15, 1.3)
    else:
        A, blocks = rnd.randint(1, min(E, max(2, int(g * rnd.uniform(0.2, 2.5))))), g * rnd.uniform(0.6, 1.1 * nm)
    w = np.array([rnd.random() ** rnd.choice([1, 3, 6]) for _ in range(A)])
    cnt = [0] * E
    for e, c in zip(rnd.sample(range(E), A), np.floor(w / w.sum() * blocks * 16).astype(int).tolist()):
        cnt[e] = c if rnd.random() < 0.9 else 0
    return cnt


def test_host_rule_properties():
    rnd = random.Random(11)
    locked, byg, sels = 0, {}, set()
    for it in range(6000):
        nm, U = rnd.choice([2, 4, 8]), rnd.choice([8, 32])
        m = ZC.model(0, 0, nm)
        g = rnd.choice(GS + [100, 1000])
        E = rnd.choice([32, 128, 256])
        cnt = _counts(rnd, nm, g, E)
        r = _check_plan(cnt, U, nm, g, m)
        if r["kh"]:
            locked += 1
            byg[g] = byg.get(g, 0) + 1
            sels.add(r["sel"])
        assert ZC.lock_fits(max(cnt) + 1, g, ZC.lock_cb(U, nm, m), nm, sum(cnt) // (16 * nm) + E + g)
    assert locked > 150 and all(byg.get(g, 0) >= 3 for g in (7, 64, 255, 256, 257)) and sels == set(range(len(ZC.LOCK_J))), (locked, byg, sels)
    # a grid of one or two ranks never locks (fewer hot ranks than the grid, and a cold line behind them)
    assert byg.get(1, 0) == 0


@pytest.mark.parametrize("which", ["note85", "build"])
def test_host_rule_equals_float_planner(which):
    """The integer rule against the float planner (support/float_planner.py), on real routing windows:
    with the planner's balance window at every tile height (the planner's own constants), and with the window of the
    build's production model (BM 128 and up: aim 1.00, LOCK_WIN8) handed to the planner's option rho."""
    H = _hand()
    U, K, E = 32, 8, 256
    n = lk = 0
    assert H["RHO"] == tuple(20 * x for x in (ZC.LOCK_LO, ZC.LOCK_AIM, ZC.LOCK_HI))
    for M, bm in ((640, 64), (1024, 64), (1280, 128), (1536, 128), (2048, 128), (2560, 128), (3072, 128), (4096, 128)):
        nm = bm // 16
        m = ZC.model(0, 0, nm).but(lock=None) if which == "note85" else ZC.model(0, 0, nm)
        win = ZC.lock_window(m)
        assert win == ((ZC.LOCK_LO, ZC.LOCK_AIM, ZC.LOCK_HI) if which == "note85" or bm < 128 else ZC.LOCK_WIN8)
        o = dict(kind="R") if which == "note85" else dict(kind="R", rho="-".join(str(20 * x) for x in win))
        for seed in range(40, 52):
            for g in (256, 255, 64):
                ids, _ = inputs.make_routing(M, E, K, "replay:prefill", seed)
                cnt = np.bincount(np.asarray(ids).reshape(-1), minlength=E)
                r = _check_plan(cnt.tolist(), U, nm, g, m)
                line, ge, cut, tw, st, _ = H["make_plan"](cnt, dict(o), U, nm, g)
                nme = [min(nm, -(-(c - r0) // 16)) for c in cnt.tolist() for r0 in range(0, c, 16 * nm)]
                fl, _ = ZC.cut_header(nme, U, g, m)
                if st["hot_ranks"] == 0 or fl & 1 or (fl & 2 and len(nme) <= g):  # hand.py HV.prep: the production plan
                    assert r["kh"] == 0, (M, seed, g)
                else:
                    assert r["kh"] == st["hot_ranks"] and ZC.LOCK_J[r["sel"]] * 50 == st["kap"], (M, seed, g, r["kh"], st)
                    assert r["tiles"] == [(e, rows) for e, _, rows in line] and r["ge"] == ge and r["cut"] == cut and r["tw"] == [tuple(x) for x in tw], (M, seed, g)
                    lk += 1
                n += 1
    assert lk > 100, (lk, n)


def _routing(kind, M, E, K, seed):
    g = torch.Generator().manual_seed(seed)
    if kind == "huge":  # every token routes to expert 0; the other slots are spread
        ids = torch.stack([torch.cat([torch.zeros(1, dtype=torch.long), 1 + torch.randperm(E - 1, generator=g)[: K - 1]]) for _ in range(M)])
    elif kind == "two":  # most work on two experts next to many small ones
        ids = torch.empty((M, K), dtype=torch.long)
        for i in range(M):
            rest = [e for e in torch.randperm(E, generator=g).tolist() if e not in (3, 4, 5, 6, E - 2)][: K - 2]
            ids[i] = torch.tensor(([3, E - 2] if i % 8 else [(i // 8) % 3 + 4, E - 2]) + rest)
    else:
        raise ValueError(kind)
    w = torch.softmax(torch.randn(M, K, generator=g), dim=1).float()
    return ids.to(torch.int32).to(DEV).contiguous(), w.to(DEV).contiguous()


def _inp(W, routing, M, seed=11):
    if routing in ("huge", "two"):
        inp = inputs.make_inputs(M, "uniform", weights=W, seed=seed)
        inp.topk_ids, inp.topk_w = _routing(routing, M, W.E, W.K, 5)
        return inp
    return inputs.make_inputs(M, routing, weights=W, seed=seed)


@pytest.fixture(scope="module")
def small_w():
    return inputs.make_weights("lock_small", "mxfp4", seed=3)


@pytest.fixture(scope="module", params=[32, 64, 128])
def small(request, small_w):
    W = small_w
    kw = dict(H=W.H, I=W.I, E=W.E, K=W.K, BM=request.param, w_dtype="fp4")
    pk = inputs.preshuffle_mxfp4(W)
    return ZMoe(ZMoeConfig(lock_on=True, plan_one=False, **kw), packed=pk), ZMoe(ZMoeConfig(lock_on=False, **kw), packed=pk), W  # (the reference is the production plan, by name: ZMOE_LEVERS=lock_on reaches every configuration that does not name the field; plan_one=False: the lock path's kernels; the one-launch plan of a lock build is tests/kernel/test_plan_one_lock.py)


# (routing, M): the rule locks at g = 64 (zipf / replay 256 - 512 at BM 128, zipf 96 - 256 at BM 64), at g = 255 - 257 (uniform 768
# at BM 32; zipf 1536 at BM 64; zipf 1024 / 1536 and replay 2048 / 3072 at BM 128: up to 24 pieces per expert) and
# returns the production plan elsewhere
CASES = [("zipf", 96), ("zipf", 256), ("zipf", 384), ("zipf", 1024), ("zipf", 1536), ("uniform", 768), ("uniform", 1536), ("replay:prefill", 256), ("replay:prefill", 2048),
         ("replay:prefill", 3072), ("balanced", 256), ("huge", 400), ("two", 333), ("uniform", 5), ("uniform", 37)]  # fmt: skip
SEEN = {}


@pytest.mark.parametrize("routing,M", CASES)
def test_device_plan_and_result(small, routing, M):
    lop, op, W = small
    inp = _inp(W, routing, M)
    ref = inp.reference()
    for g in GS:
        y = lop(inp.x, inp.topk_ids, inp.topk_w, g=g, y=torch.full((M, W.H), float("nan"), dtype=torch.bfloat16, device=DEV), direct=False)
        r = lock_compare(lop, inp.topk_ids, inp.topk_w, None, g)
        m = inputs.compare(y, ref)
        assert not m["nan"] and m["n_bad"] == 0 and lop.status() == 0, (routing, M, g, m)
        SEEN[lop.cfg.BM] = SEEN.get(lop.cfg.BM, 0) + (r["kh"] > 0)
        if r["kh"] == 0:  # the production plan: the bits of the flag-off build
            y0 = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=torch.full((M, W.H), float("nan"), dtype=torch.bfloat16, device=DEV), direct=False)
            assert torch.equal(y.view(torch.int16), y0.view(torch.int16)), (routing, M, g)
    # compute() at another grid than the plan: the whole plan is made again (the row pieces depend on the grid)
    g, g2 = 64, 255
    lop._buffers(M, g2)
    y2 = torch.full((M, W.H), float("nan"), dtype=torch.bfloat16, device=DEV)
    lop.plan(inp.topk_ids, inp.topk_w, g=g)
    lop.compute(inp.x, y2, g2)
    lop.finish()
    lock_compare(lop, inp.topk_ids, inp.topk_w, None, g2)
    m = inputs.compare(y2, ref)
    assert not m["nan"] and m["n_bad"] == 0, (routing, M, m)
    assert lop.retries == 0


def test_cases_lock(small):
    """(runs behind the cases of its build height) the device tests above are not vacuous: some of them locked."""
    assert SEEN.get(small[0].cfg.BM, 0) >= 3, SEEN


@pytest.mark.parametrize("routing,M,nl", [("zipf", 1536, 96), ("replay:prefill", 2048, 100), ("zipf", 384, 64), ("uniform", 768, 16)])
def test_device_mask(small, routing, M, nl):
    """An expert mask: the sorter emits ranks among the enabled experts, the rule sees the enabled experts' rows only."""
    lop, op, W = small
    inp = _inp(W, routing, M)
    mask = torch.zeros(W.E, dtype=torch.int32, device=DEV)
    mask[torch.randperm(W.E, generator=torch.Generator().manual_seed(nl))[:nl].to(DEV)] = 1
    ref = inputs.reference(inp.x, inp.topk_ids, inp.topk_w * mask[inp.topk_ids.long()].float(), W.W1, W.W2)
    for g in (64, 255, 256):
        y = lop(inp.x, inp.topk_ids, inp.topk_w, g=g, y=torch.full((M, W.H), float("nan"), dtype=torch.bfloat16, device=DEV), expert_mask=mask, direct=False)
        r = lock_compare(lop, inp.topk_ids, inp.topk_w, mask, g)
        m = inputs.compare(y, ref)
        y0 = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=torch.full((M, W.H), float("nan"), dtype=torch.bfloat16, device=DEV), expert_mask=mask, direct=False)
        m0 = inputs.compare(y0, ref)
        # as accurate as the flag-off build on the same input (a masked call of this small shape has a few elements at
        # the edge of the tolerance with either plan: its y is the sum of fewer routes)
        assert not m["nan"] and m["n_bad"] <= m0["n_bad"] + 3 and abs(m["rel_rms"] - m0["rel_rms"]) < 2e-5 and m["cos"] > 0.99999 and lop.status() == 0, (routing, M, nl, g, m, m0)
        if r["kh"] == 0:
            assert torch.equal(y.view(torch.int16), y0.view(torch.int16)), (routing, M, nl, g)


def test_rule_off_is_production(small):
    """ZMoe.lock_rule = False: the lock sorter with the rule switched off writes the in-tree sorter's output."""
    lop, op, W = small
    inp = _inp(W, "zipf", 1536)
    ZMoe.lock_rule = False
    try:
        y = lop(inp.x, inp.topk_ids, inp.topk_w, g=256, y=torch.full((1536, W.H), float("nan"), dtype=torch.bfloat16, device=DEV))
        r = lock_compare(lop, inp.topk_ids, inp.topk_w, None, 256, rule=False)
    finally:
        ZMoe.lock_rule = True
    y0 = op(inp.x, inp.topk_ids, inp.topk_w, g=256, y=torch.full((1536, W.H), float("nan"), dtype=torch.bfloat16, device=DEV))
    assert r["kh"] == 0 and torch.equal(y.view(torch.int16), y0.view(torch.int16))
    _same_plan(lop, op)


def _same_plan(a, b):
    """Every table of the last plans of two builds is the same, word for word."""
    torch.cuda.synchronize()
    na, nb = (int(x.num_valid[0].item()) for x in (a, b))
    assert na == nb and a.num_valid[:2].tolist() == b.num_valid[:2].tolist()
    nt = na // a.cfg.BM
    assert torch.equal(a.sorted_ids[:na], b.sorted_ids[:na]) and torch.equal(a.sorted_w[:na].view(torch.int32), b.sorted_w[:na].view(torch.int32))
    assert torch.equal(a.sorted_e[:nt], b.sorted_e[:nt])
    ca, cb = a.cuts.cpu().tolist(), b.cuts.cpu().tolist()
    ge, g = ca[0], ca[1]
    assert ca[: 4 + ge + 1] == cb[: 4 + ge + 1], (ca[:8], cb[:8])
    two = 4 + g + 1
    assert ca[two : two + nt] == cb[two : two + nt]
    return nt, ge


_DSV3 = {}


def _default_too(M, nl, x, ids, tw, mask, g, y0, b0):
    """The DEFAULT op on the call the control just ran (y0, b0: the production plan with the
    sorter's layout).  The same bits of y; the same tables word for word where the call is not laid evenly, the host
    mirror of the even layout word for word where it is (tests/kernel/test_hot_even.py laid_evenly) -> laid."""
    from test_hot_even import laid_evenly

    dop = _DSV3["default"]
    y = dop(x, ids, tw, g=g, y=torch.full((x.shape[0], dop.kw["H"]), float("nan"), dtype=torch.bfloat16, device=DEV), expert_mask=mask, direct=False)
    d = dop.build_for(M, nl)
    assert d.cfg.BM == b0.cfg.BM and not d.cfg.LOCK and not b0._hotp
    laid = laid_evenly(d, ids, tw, mask, g)
    if not laid:
        _same_plan(d, b0)
    assert torch.equal(y.view(torch.int16), y0.view(torch.int16)) and dop.status() == 0, ("default op", M, g)
    return laid


@pytest.fixture(scope="module")
def dsv3():
    W = inputs.make_weights("dsv3", "mxfp4", seed=0)
    pk = inputs.preshuffle_mxfp4(W)
    kw = dict(H=W.H, I=W.I, E=W.E, K=W.K, w_dtype="fp4")
    # the reference: the production plan, by name: lock_on=False and hot_even=False (the
    # sorter's layout: the one the lock sorter writes where its rule returns the production plan).  _DSV3: the DEFAULT op
    # (it lays hot experts evenly in a call on the aligned grid), for the controls below.
    _DSV3["default"] = ZMoeOp(packed=pk, **kw)
    return ZMoeOp(packed=pk, lock_on=True, plan_one=False, **kw), ZMoeOp(packed=pk, lock_on=False, hot_even=False, **kw), W


@pytest.mark.parametrize("M", [1024, 1536, 2048])
def test_dsv3_lock(dsv3, M):
    """DeepSeek-V3 shape, real prefill routing where the rule locks: every g, plan against the mirror, result against the reference."""
    lop, op, W = dsv3
    inp = inputs.make_inputs(M, "replay:prefill", weights=W, seed=1)
    ref = inp.reference()
    b = lop.build_for(M)
    locked = 0
    for g in GS + [None]:
        y = lop(inp.x, inp.topk_ids, inp.topk_w, g=g, y=torch.full((M, W.H), float("nan"), dtype=torch.bfloat16, device=DEV))
        r = lock_compare(b, inp.topk_ids, inp.topk_w, None, 256 if g is None else g)
        locked += r["kh"] > 0
        m = inputs.compare(y, ref)
        assert not m["nan"] and m["n_bad"] <= 100 and m["cos"] > 0.99999 and lop.status() == 0, (M, g, m)
        y0 = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=torch.full((M, W.H), float("nan"), dtype=torch.bfloat16, device=DEV))
        m0 = inputs.compare(y0, ref)
        assert m["n_bad"] <= m0["n_bad"] + 8 and abs(m["rel_rms"] - m0["rel_rms"]) < 2e-5, (M, g, m, m0)  # as accurate as the production plan
        if r["kh"] == 0:
            assert torch.equal(y.view(torch.int16), y0.view(torch.int16)), (M, g)
    assert locked >= 3, (M, locked)  # g = 255, 256, 257, None
    assert lop.retries == 0 and lop.fallbacks == 0


CONTROLS = [(512, "replay:prefill"), (640, "replay:prefill"), (896, "replay:prefill"), (3584, "replay:prefill"), (4096, "replay:prefill"), (1024, "uniform"), (2048, "uniform"),
            (4096, "uniform"), (1024, "balanced"), (2048, "balanced"), (4096, "balanced"), (300, "replay:prefill"), (64, "replay:decode")]  # fmt: skip


@pytest.mark.parametrize("M,routing", CONTROLS)
def test_dsv3_controls(dsv3, M, routing):
    """Where the rule must return the production plan: identical tables, identical bits of y (g = None and 256)."""
    lop, op, W = dsv3
    laid = 0
    for seed in (0, 7):
        inp = inputs.make_inputs(M, routing, weights=W, seed=seed)
        for g in (None, 256):
            y = lop(inp.x, inp.topk_ids, inp.topk_w, g=g, y=torch.full((M, W.H), float("nan"), dtype=torch.bfloat16, device=DEV), direct=False)
            y0 = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=torch.full((M, W.H), float("nan"), dtype=torch.bfloat16, device=DEV), direct=False)
            b, b0 = lop.build_for(M), op.build_for(M)
            _same_plan(b, b0)
            assert b.cfg.LOCK == (b.cfg.BM > 16)
            if b.cfg.LOCK:
                assert int(b.num_valid._base[ZC.LOCK_W].item()) == 0, (M, routing, seed, g)
            assert torch.equal(y.view(torch.int16), y0.view(torch.int16)) and lop.status() == 0 and op.status() == 0, (M, routing, seed, g)
            laid += _default_too(M, None, inp.x, inp.topk_ids, inp.topk_w, None, g, y0, b0)
    # the default op lays hot experts evenly at g = None in the real prefill controls of the 32- and 64-row builds (both seeds)
    assert laid == (2 if (M, routing) in ((512, "replay:prefill"), (640, "replay:prefill"), (896, "replay:prefill"), (300, "replay:prefill")) else 0), (M, routing, laid)


@pytest.mark.parametrize("M", [1024, 2048, 4096, 8192])
def test_dsv3_dep8_control(dsv3, M):
    """An expert-parallel shard (32 of 256 experts; the tokens with a route there): the rule returns the production plan.
    (M 8192: more than 2048 tokens reach the shard: the sorter's three count kernels under a mask.)"""
    lop, op, W = dsv3
    nl = W.E // 8
    mask = torch.zeros(W.E, dtype=torch.int32, device=DEV)
    mask[:nl] = 1
    laid = 0
    for dep in (3, 5):
        inp = inputs.make_inputs(M, "replay:prefill", weights=W, seed=dep)
        ids = (inp.topk_ids - dep * nl) % W.E
        keep = (ids < nl).any(1)
        x, ids, tw = inp.x[keep].contiguous(), ids[keep].contiguous().to(torch.int32), inp.topk_w[keep].contiguous()
        Mk = x.shape[0]
        y = lop(x, ids, tw, y=torch.full((Mk, W.H), float("nan"), dtype=torch.bfloat16, device=DEV), expert_mask=mask, direct=False)
        y0 = op(x, ids, tw, y=torch.full((Mk, W.H), float("nan"), dtype=torch.bfloat16, device=DEV), expert_mask=mask, direct=False)
        b, b0 = lop.build_for(Mk, nl), op.build_for(Mk, nl)
        _same_plan(b, b0)
        if b.cfg.LOCK:
            assert int(b.num_valid._base[ZC.LOCK_W].item()) == 0
            lock_compare(b, ids, tw, mask, 256)
        assert torch.equal(y.view(torch.int16), y0.view(torch.int16)) and lop.status() == 0
        laid += _default_too(Mk, nl, x, ids, tw, mask, None, y0, b0)
    assert laid == (0 if M == 1024 else 2), (M, laid)  # the default op lays the shard's hot experts evenly (32- / 64-row builds: M 2048 - 8192, both shards; M 1024: 16 rows)


def test_window_of_the_build():
    """The balance window belongs to the build height: the float planner's below BM 128, aim 1.00 inside the
    planner's bounds from BM 128 on, so that a BM 128 build locks no call that the planner's rule leaves to production."""
    for nm in (1, 2, 4):
        assert ZC.model(7168, 0.53, nm).lock is None and ZC.lock_window(ZC.model(7168, 0.53, nm)) == (40, 46, 53)
    for nm in (8, 16):
        assert ZC.lock_window(ZC.model(7168, 0.53, nm)) == ZC.LOCK_WIN8 == (44, 50, 53)
    assert ZC.LOCK_LO <= ZC.LOCK_WIN8[0] <= ZC.LOCK_WIN8[1] <= ZC.LOCK_WIN8[2] <= ZC.LOCK_HI
    rnd = random.Random(96)
    both = only_old = 0
    for it in range(1500):
        g, E, U = rnd.choice([64, 255, 256, 257]), rnd.choice([128, 256]), rnd.choice([8, 32])
        cnt = _counts(rnd, 8, g, E)
        new, old = ZC.lock_table(cnt, U, 8, g, ZC.model(0, 0, 8)), ZC.lock_table(cnt, U, 8, g, ZC.model(0, 0, 8).but(lock=None))
        assert old["kh"] > 0 or new["kh"] == 0, (it, g, E, U)
        both += new["kh"] > 0
        only_old += old["kh"] > 0 and new["kh"] == 0
    assert both > 40 and only_old > 3, (both, only_old)


@pytest.mark.parametrize("bm,win", [(128, (40, 46, 53)), (128, (36, 42, 49)), (64, (44, 50, 53))])
def test_other_balance_window(small_w, bm, win):
    """A cost model may carry another balance window than its build's (CostModel.lock): the device evaluates it as
    the host mirror does.  (40-46-53 is the float planner's: the default below BM 128; 44-50-53 the default from BM 128 on.)"""
    W = small_w
    pk = inputs.preshuffle_mxfp4(W)

    class Op(ZMoe):
        def cost_model(self):
            return super().cost_model().but(lock=win)

    op = Op(ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=bm, w_dtype="fp4", lock_on=True, plan_one=False), packed=pk)
    assert ZC.lock_window(op.cost) == win != ZC.lock_window(ZMoe.cost_model(op))
    locked = 0
    # (two more cases, which lock at BM 64 under 44-50-53 (by the host mirror only zipf 1536 of the first five
    # does, and the count below wants two); the threshold is unchanged)
    for routing, M, g in SKEW_CASES + [("zipf", 1024, 255), ("replay:prefill", 192, 64), ("uniform", 1536, 255)]:
        inp = _inp(W, routing, M)
        y = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=torch.full((M, W.H), float("nan"), dtype=torch.bfloat16, device=DEV), direct=False)
        r = lock_compare(op, inp.topk_ids, inp.topk_w, None, g)
        locked += r["kh"] > 0
        m = inputs.compare(y, inp.reference())
        assert not m["nan"] and m["n_bad"] == 0 and op.status() == 0, (win, routing, M, g, m)
    assert locked >= 2, (win, locked)


@pytest.mark.pins_default("lock_on")
def test_flag_default():
    c = ZMoeConfig(H=7168, I=2048, E=256, K=8, BM=128, w_dtype="fp4")
    assert c.lock_on is False and not c.LOCK


def test_flag_default_and_builds():
    c = ZMoeConfig(H=7168, I=2048, E=256, K=8, BM=128, w_dtype="fp4", lock_on=False)
    assert c.lock_on is False and not c.LOCK
    assert ZMoeConfig(H=7168, I=2048, E=256, K=8, BM=128, w_dtype="fp4", lock_on=True).LOCK
    assert not ZMoeConfig(H=7168, I=2048, E=256, K=8, BM=16, w_dtype="fp4", lock_on=True).LOCK  # no row pieces in one-block tiles
    assert not ZMoeConfig(H=7168, I=2048, E=256, K=8, BM=64, w_dtype="fp4", lock_on=True).GAP  # the compute kernel is the default build's
    for bad in (dict(chain_on=True), dict(fit_on=True)):
        with pytest.raises(AssertionError):
            ZMoeConfig(H=7168, I=2048, E=256, K=8, BM=64, w_dtype="fp4", lock_on=True, **bad)
    with pytest.raises(AssertionError):
        ZMoeConfig(H=7168, I=2048, E=512, K=8, BM=64, w_dtype="fp4", lock_on=True)


SKEW_CASES = [("zipf", 1536, 256), ("replay:prefill", 2048, 255), ("zipf", 384, 64), ("uniform", 768, 257)]


@pytest.mark.parametrize("mask", [1, 14, 5, 10])
def test_skew_lock_sorter(small_w, mask):
    """Wavefront skew behind every barrier of the lock sorter and of the plan tail's cut table: the wavefronts
    of the mask sleep 5 us there.  The plan is the mirror's, y is that of the build without skew, bit for bit."""
    W = small_w
    pk = inputs.preshuffle_mxfp4(W)
    for bm in (64, 128):
        kw = dict(H=W.H, I=W.I, E=W.E, K=W.K, BM=bm, w_dtype="fp4", lock_on=True, plan_one=False)
        ref_op, sk = ZMoe(ZMoeConfig(**kw), packed=pk), ZMoe(ZMoeConfig(wskew=(mask, 5, ("L",)), **kw), packed=pk)
        locked = 0
        for routing, M, g in SKEW_CASES:
            inp = _inp(W, routing, M)
            y0 = ref_op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=torch.full((M, W.H), float("nan"), dtype=torch.bfloat16, device=DEV), direct=False)
            for _ in range(3):
                y = sk(inp.x, inp.topk_ids, inp.topk_w, g=g, y=torch.full((M, W.H), float("nan"), dtype=torch.bfloat16, device=DEV), direct=False)
                r = lock_compare(sk, inp.topk_ids, inp.topk_w, None, g)
                assert torch.equal(y.view(torch.int16), y0.view(torch.int16)) and sk.status() == 0, (bm, routing, M, g, mask)
            locked += r["kh"] > 0
        assert locked >= 1, (bm, mask)


@pytest.mark.controls
def test_skew_finds_a_missing_barrier(small_w):
    """The debug build that reads the record of its expert WITHOUT the barrier behind the store (xdbg "lnobar"): with
    the wavefronts 1 - 3 held back the lanes of wavefront 0 read cells of the other wavefronts that are not written
    yet.  The skew scan above would not be worth much if this build passed it."""
    W = small_w
    pk = inputs.preshuffle_mxfp4(W)
    kw = dict(H=W.H, I=W.I, E=W.E, K=W.K, BM=64, w_dtype="fp4", lock_on=True, plan_one=False)  # the lock sorter itself (plan_one would plan in one launch)
    bad = ZMoe(ZMoeConfig(wskew=(14, 30, ("L",)), xdbg=("lnobar",), **kw), packed=pk)
    bad.cfg.__dict__  # (a frozen dataclass: nothing to set)
    wrong = 0
    for routing, M, g in SKEW_CASES:
        inp = _inp(W, routing, M)
        ZMoe.check = False
        try:
            bad._buffers(M, g)
            bad.plan(inp.topk_ids, inp.topk_w, g=g)
            torch.cuda.synchronize()
        finally:
            ZMoe.check = True
        try:
            lock_compare(bad, inp.topk_ids, inp.topk_w, None, g)
        except AssertionError:
            wrong += 1
    assert wrong >= 1, "the build without the barrier was not caught by the skew"
