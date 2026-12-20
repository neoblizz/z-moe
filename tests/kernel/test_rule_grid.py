"""Tests of rows at the rule's own grid (g = None, which is what a caller runs).  The rows are held to the reference
by the rule of the goal matrix.

The goal matrix (goal_matrix.py) passes a grid in every row, and three plans exist only at the rule's grid.
These are the even layout of hot experts, the pass-aligned cut, and the lock rule in a call whose grid the rule
would align.  This file runs a sample of such rows and checks which path each one took.

    python -m pytest tests/kernel/test_rule_grid.py
"""

import dataclasses
import gc

import pytest
import torch

from support import inputs
from zmoe.kernel import op as ZO
from zmoe.kernel import zmoe as Z
from support.lockchk import lock_compare
import goal_matrix as GM
from test_decode_plans import nan_y
from test_fast import OPSET, goal_status, levers, same
from test_hot_even import _kh, _same_plan, laid_evenly
from test_plan_one import detector

pytestmark = pytest.mark.gpu

DEV = "cuda"
inputs.SHAPES.setdefault("lock_small", (128, 8, 256, 512))  # E, K, H, I (tests/kernel/test_lock_rule.py)
_BF16 = {}

# (op, M, routing, seed, mask, forced height, path, tile height, what the host mirrors say: tiles; hot experts / share / hot ranks)
ROWS = [
    ("default", 576, "replay:prefill", 1, None, None, "laid", 64),  # 207 tiles; 25 experts of several
    ("default", 512, "replay:prefill", 1, None, None, "laid", 32),  # 239; 44
    ("default", 768, "replay:prefill", 2, "m200", None, "laid", 64),  # a mask of 200 experts: 163; 30
    ("default", 1024, "replay:prefill", 2, "m128", None, "laid", 64),  # a shard of 128 experts, the shard rule's height: 109; 19
    ("default", 600, "one-set", 0, "one7", 64, "laid", 64),  # every token on ONE expert, 64 rows forced: 10 tiles of it
    ("default", 1024, "replay:prefill", 0, None, None, "sorter", 64),  # 261 tiles on 256 workgroups
    ("fast", 576, "replay:prefill", 1, None, None, "kept+laid", 64),  # q15 + lock_on: the rule keeps; 207; 25
    ("fast", 512, "replay:prefill", 1, None, None, "laid", 32),  # q15: 239; 44
    ("fast", 1024, "replay:prefill", 2, "m128", None, "kept+laid", 64),
    ("fast", 600, "one-set", 0, "one7", 64, "kept+laid", 64),
    ("fast", 1024, "replay:prefill", 0, None, None, "locked", 64),  # the rule locks: 91 hot ranks
    ("fast", 64, "replay:decode", 0, None, None, "cut", 16),  # 146 tiles: shares of 20 units
    ("fast", 28, "uniform", 1, None, None, "cut", 16),  # M K = 224 below the grid of 256: 151 tiles, shares of 20 units
    ("fast", 128, "replay:decode", 0, "m200", None, "cut", 16),  # under a mask of 200 experts: 137 tiles
]


def _free():
    gc.collect()
    torch.cuda.empty_cache()


@pytest.fixture(scope="module")
def ops():
    W = inputs.make_weights("dsv3", "mxfp4", False, 0)
    kw = dict(H=W.H, I=W.I, E=W.E, K=W.K, w_dtype="fp4")
    for bm in (32, 64):  # the plan kernels of the new default (those of hot_even=False are the tag's)
        for extra in (dict(), dict(fast=True)):
            detector(lambda: Z.compile_only(Z.ZMoeConfig(BM=bm, **kw, **extra), compute=False))
    pk = inputs.preshuffle_mxfp4(W)
    perm = torch.randperm(W.E, generator=torch.Generator().manual_seed(4242)).tolist()
    masks = {}
    for name, en in (("m200", perm[:200]), ("m128", perm[:128]), ("one7", [7])):
        masks[name] = torch.zeros(W.E, dtype=torch.int32, device=DEV)
        masks[name][torch.as_tensor(sorted(en), device=DEV)] = 1
    d = dict(W=W, masks=masks, default=ZO.ZMoeOp(packed=pk, **kw), tag=ZO.ZMoeOp(packed=pk, hot_even=False, **kw),
             fast=ZO.ZMoeOp(packed=pk, fast=True, **kw), fasttag=ZO.ZMoeOp(packed=pk, fast=True, hot_even=False, **kw))  # fmt: skip
    yield d
    d.clear()
    del W, pk
    _free()


def _input(W, M, routing, seed):
    if routing == "one-set":  # every token names the same 8 experts (with the mask one7: ONE expert has all the rows)
        return GM.custom(W, M, [[7, 0, 1, 2, 3, 4, 5, W.E - 1]] * M, "one-set")
    return inputs.make_inputs(M, routing, W, seed)


def _counters(zop):
    return (zop.retries, zop.fallbacks, zop.wide_fallbacks, zop.plan_fallbacks, zop.dedups)


@pytest.mark.parametrize("name,M,routing,seed,mname,bmf,path,bm", ROWS, ids=[f"{r[0]}-{r[2].split(':')[-1]}{r[1]}-{r[4] or 'all'}-{r[6]}" for r in ROWS])
def test_row(ops, name, M, routing, seed, mname, bmf, path, bm):
    W, zop = ops["W"], ops[name]
    inp = _input(W, M, routing, seed)
    mask = ops["masks"][mname] if mname else None
    rinp = inp
    if mask is not None:  # the reference of a masked call: the routes to disabled experts weigh nothing
        wz = inp.topk_w.clone()
        wz[mask[inp.topk_ids.long()] == 0] = 0
        rinp = inputs.MoEInputs(W, M, inp.routing, inp.seed, inp.x, inp.topk_ids, wz)
    c0, ys = _counters(zop), []
    for _ in range(3):
        y = nan_y(M, W.H)
        zop(inp.x, inp.topk_ids, inp.topk_w, y=y, expert_mask=mask, bm=bmf)  # g = None: the rule's grid
        ys.append(y)
    b = zop._last
    c = b.cfg
    # ---- the build the op chose: its height, the preset's fields (fast) or none (default), the layout's flag by the build
    assert c.BM == bm and (bmf is not None or b is zop.build_for(M, None if mask is None else zop.enabled(mask)))
    assert levers(c) == (OPSET["fp4", bm] if name == "fast" else ()) and c.hot_even is (bm in (32, 64)) and b._hotp is (bm in (32, 64))  # (OPSET: the fast op's builds on these weights of one scale: the preset without the exponents, the tag's)
    used_direct = bmf is None and bool(c.direct_ok(M))
    ids, tw = inp.topk_ids, inp.topk_w
    # ---- the path this call took
    if path in ("laid", "kept+laid"):
        assert not used_direct and (not c.LOCK or _kh(b) == 0) and bool(c.LOCK) is (path == "kept+laid"), (path, c.LOCK)
        assert laid_evenly(b, ids, tw, mask, None), "the call was to lay hot experts evenly"
    elif path == "sorter":
        assert not used_direct and not c.LOCK and not laid_evenly(b, ids, tw, mask, None)
    elif path == "locked":
        kh = _kh(b)
        r = lock_compare(b, ids, tw, mask, c.CUS)  # the device's plan against the host mirror of the rule, word for word
        assert c.LOCK and not used_direct and kh > 0 and r["kh"] == kh, (kh, r["kh"])
    elif path == "cut":
        n = torch.bincount(ids.flatten().long(), minlength=c.E)
        if mask is not None:
            n = n * (mask != 0).long()
        share = Z.pass_cut_share(int(((n + c.BM - 1) // c.BM).sum()), c.U, c.CUS, c.pcut, c.CUS, c.SEAM)
        assert used_direct and c.pcut == 4 and share > 0, (share, c.pcut)
    # ---- the result: the goal matrix's rule; three launches with equal bits; nothing repaired on the way
    st, q, nbad = goal_status(rinp, ys[0])
    assert st in ("PASS", "PASS(ties)"), (st, q, nbad)
    assert same(ys[0], ys[1]) and same(ys[0], ys[2]) and zop.status() == 0 and _counters(zop) == c0, (_counters(zop), c0)
    # ---- the layout changes no bit: the same call on the op without it (default: the kernel of the tag zmoe-r13c)
    if name == "default" or path in ("laid", "kept+laid"):
        top = ops["tag" if name == "default" else "fasttag"]
        y0 = nan_y(M, W.H)
        top(inp.x, inp.topk_ids, inp.topk_w, y=y0, expert_mask=mask, bm=bmf)
        t = top._last
        assert t.cfg.BM == bm and not t._hotp and t.cfg == dataclasses.replace(c, hot_even=False)
        assert same(ys[0], y0) and top.status() == 0, ("the bits of the op with hot_even=False", name, M, routing)
        if path == "sorter":
            _same_plan(b, t)
        if path in ("laid", "kept+laid") and not c.LOCK:  # ... though the tables are others (a lock_on build of the tag has the lock path's tables)
            assert not torch.equal(b.sorted_ids[: int(b.num_valid[0].item())], t.sorted_ids[: int(t.num_valid[0].item())])
    inp._ref.clear()
    rinp._ref.clear()


def test_paths_of_the_sample():
    """No launch: the sample holds every path for both ops (so that a row dropped later is noticed here)."""
    seen = {(r[0], r[6]) for r in ROWS}
    assert {("default", "laid"), ("default", "sorter"), ("fast", "laid"), ("fast", "kept+laid"), ("fast", "locked"), ("fast", "cut")} <= seen
    assert sum(r[6] == "cut" for r in ROWS) == 3 and sum("laid" in r[6] for r in ROWS) == 9 and any(r[1] * 8 < 256 for r in ROWS if r[6] == "cut")
    assert {r[4] for r in ROWS} == {None, "m200", "m128", "one7"} and {r[7] for r in ROWS} == {16, 32, 64}


@pytest.mark.parametrize("routing,M,seed,want", [("zipf", 384, 1, True), ("replay:prefill", 576, 1, True), ("zipf", 1024, 1, False)])
def test_bf16_default_lays_evenly(routing, M, seed, want):
    """bf16 weights, small shape, the default 32-row build (its one-launch plan is the MXFP4 builds' listing): a call on
    the aligned grid with hot experts is laid evenly (174 tiles, 18 experts of several; 199, 34), one with more tiles
    than workgroups (311) keeps the sorter's layout; the plan is the host mirror's word for word, y is right against the
    fp64 reference, twice the same, and has the bits of the build with hot_even=False."""
    key = "bf16_small"
    if key not in _BF16:
        W = inputs.make_weights("lock_small", "bf16", seed=5)
        kw = dict(H=W.H, I=W.I, E=W.E, K=W.K, BM=32, w_dtype="bf16")
        detector(lambda: Z.compile_only(Z.ZMoeConfig(**kw), compute=False))
        hop = Z.ZMoe(Z.ZMoeConfig(**kw), W.Wg, W.Wu, W.W2)
        _BF16[key] = (W, hop, Z.ZMoe(Z.ZMoeConfig(hot_even=False, **kw), share=hop))
    W, hop, top = _BF16[key]
    assert hop.cfg.hot_even is True and hop._hotp and not top._hotp and hop.plan1 is not None
    inp = inputs.make_inputs(M, routing, W, seed)
    n0 = hop.plan_ones
    y = hop(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(M, W.H), direct=False)
    assert laid_evenly(hop, inp.topk_ids, inp.topk_w, None, None) is want, (routing, M)
    st, q, nbad = goal_status(inp, y)  # the goal matrix's rule
    assert st in ("PASS", "PASS(ties)") and hop.status() == 0, (routing, M, st, q, nbad)
    y0 = top(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(M, W.H), direct=False)
    assert same(y, y0) and same(y, hop(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(M, W.H), direct=False)), (routing, M)
    if not want:
        _same_plan(hop, top)
    assert hop.plan_ones == n0 + 2 and hop.plan_fallbacks == 0 and hop.retries == 0 and top.status() == 0
    if (routing, M) == ("zipf", 1024):  # the last case: release the weights
        _BF16.clear()
        _free()

