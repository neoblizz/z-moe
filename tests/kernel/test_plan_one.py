"""Tests of ZMoeConfig.plan_one, which runs the sorter and the plan tail as one launch.

  1. A build it does not apply to (more experts than compute units, share_n > 1, dup_check off) plans as before.
  2. Every buffer the plan leaves equals the one of the sorter and the plan tail, whole buffer against whole
     buffer, for distinct expert ids: routings, expert masks, grids, tile heights.
  3. y has the same bits, a flag wait that gives up falls back to the sorter path and duplicate ids are handled.
Every kernel built here goes through the miscompile detector before it is launched.

    python -m pytest tests/kernel/test_plan_one.py
"""

import glob
import os
import tempfile
import types
from dataclasses import replace

import pytest
import torch

from support import inputs
from zmoe.kernel import zmoe as Z
from zmoe.kernel.op import ZMoeOp
from zmoe.kernel.checks import halfcopy
from test_decode_plans import nan_y
from test_argument_gaps_and_duplicates import DUP, close, dup_inputs
from test_any_grid import verify

pytestmark = pytest.mark.gpu

DEV = "cuda"
inputs.SHAPES.setdefault("gm_small", (128, 8, 256, 512))
inputs.SHAPES.setdefault("p1_e16", (16, 4, 256, 256))
PAT = 0x5A5A5A5A
_ISA = None


def detector(build):
    """build(): compiles kernels without launching them -> assert that no final ISA written meanwhile has a CONFIRMED
    use of a never-stored kernel argument."""
    global _ISA
    if _ISA is None:
        _ISA = tempfile.mkdtemp(prefix="zmoe-p1-isa-")
    old = {k: os.environ.get(k) for k in ("FLYDSL_DEBUG_DUMP_ASM", "FLYDSL_DUMP_DIR")}
    os.environ["FLYDSL_DEBUG_DUMP_ASM"], os.environ["FLYDSL_DUMP_DIR"] = "1", _ISA
    try:
        build()
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    for f in glob.glob(_ISA + "/**/*.s", recursive=True):
        bad = halfcopy.confirmed(halfcopy.analyse(f)[3])
        os.remove(f)
        assert not bad, ("miscompile detector: NOT launched", bad[:2])


_OPS = {}


def plan_ops(name, bm, wd="bf16", **kw):
    """Two ZMoe of one configuration without weights (plan() only): flag off, flag on.  The one-launch plan here is the
    one that keeps the sorter's layout (hot_even=False: the copy of a plan_one=False configuration carries it, and
    that is not the default of a 32- / 64-row build: plan_default)."""
    key = (name, bm, wd, tuple(sorted(kw.items())))
    if key not in _OPS:
        E, K, H, I = inputs.SHAPES[name]  # noqa: E741
        cfg = Z.ZMoeConfig(H=H, I=I, E=E, K=K, BM=bm, w_dtype=wd, **dict(dict(plan_one=False), **kw))  # (on by default)
        dummy = torch.zeros(64, dtype=torch.uint8, device=DEV)
        fake = types.SimpleNamespace(w1=dummy, s1=dummy, w2=dummy, s2=dummy)
        detector(lambda: Z.compile_only(replace(cfg, plan_one=True), compute=False))
        _OPS[key] = (Z.ZMoe(cfg, share=fake), Z.ZMoe(replace(cfg, plan_one=True), share=fake))
        assert not _OPS[key][1].cfg.hot_even and not _OPS[key][1]._hotp
    return _OPS[key]


def plan_default(name, bm, wd="bf16"):
    """The DEFAULT build's one-launch plan (plan() only, no weights).  Where the build can take it
    (hot_even: the 32-row builds, the 64-row builds of 24 units a tile or more) it lays hot experts evenly in a call on
    the aligned grid; elsewhere it IS plan_ops' second op (the same configuration)."""
    key = (name, bm, wd, "default")
    if key not in _OPS:
        E, K, H, I = inputs.SHAPES[name]  # noqa: E741
        cfg = Z.ZMoeConfig(H=H, I=I, E=E, K=K, BM=bm, w_dtype=wd)
        B = plan_ops(name, bm, wd)[1]
        if cfg == B.cfg:
            _OPS[key] = B
        else:
            assert cfg.hot_even and replace(cfg, hot_even=False) == B.cfg
            dummy = torch.zeros(64, dtype=torch.uint8, device=DEV)
            detector(lambda: Z.compile_only(cfg, compute=False))
            _OPS[key] = Z.ZMoe(cfg, share=types.SimpleNamespace(w1=dummy, s1=dummy, w2=dummy, s2=dummy))
            assert _OPS[key]._hotp
    return _OPS[key]


def subsets(M, E, K, gen):
    return torch.rand((M, E), generator=gen).argsort(dim=1)[:, :K].to(torch.int32)


def routing(kind, M, E, K, gen):
    if kind == "uniform":
        return subsets(M, E, K, gen)
    if kind == "zipf":
        gum = -torch.log(-torch.log(torch.rand((M, E), generator=gen).clamp_min(1e-12)))
        return (gum - torch.log(torch.arange(1, E + 1).float())).topk(K, dim=1).indices.to(torch.int32)
    if kind == "hot":  # every token names the last expert
        return torch.cat([subsets(M, E - 1, K - 1, gen), torch.full((M, 1), E - 1, dtype=torch.int32)], 1)
    raise ValueError(kind)


def masks(E, gen):
    half = (torch.rand(E, generator=gen) < 0.5).to(torch.int32)
    shard = torch.zeros(E, dtype=torch.int32)
    shard[: max(1, E // 8)] = 1
    return [None, half, shard, torch.zeros(E, dtype=torch.int32)]


def planned(op, ids, tw, mask, g, M):
    op._buffers(M, 256 if g is None else max(g, 256))
    op.sorted_ids.fill_(PAT)
    op.sorted_w.view(torch.int32).fill_(PAT)
    op.sorted_e.fill_(0)
    op.rmeta.fill_(PAT)
    op.num_valid.zero_()
    op.cuts.zero_()
    op.flags[:2] = 0
    op._stamp_ok = op._stamp
    op.plan(ids, tw, mask, g)
    torch.cuda.synchronize()
    nt = int(op.num_valid[0]) // op.cfg.BM
    return dict(num_valid=op.num_valid.clone(), sorted_ids=op.sorted_ids.clone(), sorted_w=op.sorted_w.view(torch.int32).clone(), sorted_e=op.sorted_e[:nt].clone(),
                rmeta=op.rmeta.clone(), cuts=op.cuts.clone(), dup=int(op.flags[1]))  # fmt: skip


# ------------------------------------------------------------------------------------------- 1. where it applies
def test_default_off_and_where_it_applies():
    base = dict(H=7168, I=2048, E=256, K=8, w_dtype="fp4", BM=128)
    d = Z.ZMoeConfig(**base)  # on by default; the old value is reachable
    assert d.plan_one is True and d.P1 and not d.GAP
    c = Z.ZMoeConfig(**base, plan_one=False)
    assert not c.plan_one and not c.P1 and not c.GAP
    assert Z.ZMoeConfig(**base, plan_one=True).P1 and not Z.ZMoeConfig(**base, plan_one=True).GAP  # the compute kernel is not touched
    assert not Z.ZMoeConfig(**dict(base, E=384), plan_one=True).P1  # a workgroup and a lane per expert: at most CUS / 256
    assert not Z.ZMoeConfig(**base, plan_one=True, share_n=2).P1  # its workgroups wait while they hold their CU
    assert not Z.ZMoeConfig(**base, plan_one=True, dup_check=False).P1  # the failure word is the dup word


def test_not_applicable_plans_as_before():
    inputs.SHAPES.setdefault("p1_e300", (300, 4, 256, 256))
    E, K, H, I = inputs.SHAPES["p1_e300"]  # noqa: E741
    cfg = Z.ZMoeConfig(H=H, I=I, E=E, K=K, BM=16, w_dtype="bf16", plan_one=True)
    dummy = torch.zeros(64, dtype=torch.uint8, device=DEV)
    op = Z.ZMoe(cfg, share=types.SimpleNamespace(w1=dummy, s1=dummy, w2=dummy, s2=dummy))
    assert op.plan1 is None
    gen = torch.Generator().manual_seed(3)
    ids, tw = subsets(400, E, K, gen).to(DEV), torch.rand((400, K), generator=gen).to(DEV)
    b = planned(op, ids, tw, None, None, 400)
    assert op.plan_ones == 0 and int(b["num_valid"][1]) == 400 and int(b["num_valid"][0]) % 16 == 0


@pytest.mark.parametrize("bm,M", [(32, 40000), (128, 140000)])
def test_call_above_the_limits_plans_as_before(bm, M):
    """A call of more than P1_MMAX tokens or of more than P1_TMAX tiles is planned by the sorter's kernels and the plan
    tail, also in a build that has the one-launch plan.  Both calls are above both limits.  The default build of the
    toy shape, y against the reference."""
    W = inputs.make_weights("toy", "mxfp4", seed=2)
    cfg = Z.ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=bm, w_dtype="fp4")
    assert cfg.P1 and M > Z.P1_MMAX and M * W.K // bm + W.E > Z.P1_TMAX
    detector(lambda: Z.compile_only(cfg))
    op = Z.ZMoe(cfg, packed=inputs.preshuffle_mxfp4(W))
    inp = inputs.make_inputs(M, "uniform", weights=W, seed=3)
    y = op(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(M, W.H))
    torch.cuda.synchronize()
    m = inputs.compare(y, inp.reference())
    assert op.plan1 is not None and op.plan_ones == 0 and op.status() == 0 and op.retries == 0
    assert not m["nan"] and m["cos"] > 0.99999, m


# ------------------------------------------------------------------------------------------- 2. the plan's buffers
@pytest.mark.parametrize("name,bm,wd", [("p1_e16", 16, "bf16"), ("p1_e16", 32, "bf16"), ("gm_small", 16, "fp4"), ("gm_small", 64, "fp4")])
@pytest.mark.parametrize("M", [1, 17, 300, 1024, 1025, 2049, 4096])
def test_plan_buffers(name, bm, wd, M):
    """Whole buffers against the sorter + plan tail's; the three paths of the in-tree sorter (one kernel, two, four).
    That for the one-launch plan with hot_even=False (B), AND the default build's (C):
    whole buffers against the sorter's in every call that is not laid evenly, the host mirror of the even layout word
    for word (tests/kernel/test_hot_even.py laid_evenly) in a call that is (same row count, same tiles, same experts)."""
    from test_hot_even import laid_evenly

    A, B = plan_ops(name, bm, wd)
    C = plan_default(name, bm, wd)
    E, K = A.cfg.E, A.cfg.K
    if M * K // bm + min(E, M * K) > Z.P1_TMAX:
        pytest.skip("more tiles than the one-launch plan's table")
    gen = torch.Generator().manual_seed(100 + M)
    n0, nc, laid = B.plan_ones, C.plan_ones, 0
    for kind in ("uniform", "zipf", "hot"):
        ids, tw = routing(kind, M, E, K, gen).to(DEV).contiguous(), torch.rand((M, K), generator=gen).to(DEV)
        for mask, g in zip(masks(E, gen), (None, 64, 7, 300)):
            mk = None if mask is None else mask.to(DEV)
            a, b = planned(A, ids, tw, mk, g, M), planned(B, ids, tw, mk, g, M)
            diff = [k for k in a if k != "dup" and not torch.equal(a[k], b[k])]
            assert not diff and a["dup"] == 0 and b["dup"] == 0, (kind, g, diff, a["dup"], b["dup"])
            if C is not B:  # the default build
                c = planned(C, ids, tw, mk, g, M)
                if laid_evenly(C, ids, tw, mk, g):
                    laid += 1
                    assert torch.equal(a["num_valid"], c["num_valid"]) and torch.equal(a["sorted_e"], c["sorted_e"]) and c["dup"] == 0, (kind, g)
                    assert not torch.equal(a["sorted_ids"], c["sorted_ids"]), (kind, g)  # ... and it is another layout than the sorter's
                else:
                    diff = [k for k in a if k != "dup" and not torch.equal(a[k], c[k])]
                    assert not diff and c["dup"] == 0, ("default build", kind, g, diff, c["dup"])
    assert B.plan_ones == n0 + 12 and B.plan_fallbacks == 0 and A.plan_ones == 0
    assert (C is not B) == (bm == 32) and (C is B or (C.plan_ones == nc + 12 and C.plan_fallbacks == 0))
    assert laid >= 1 or (name, bm, M) != ("p1_e16", 32, 300), (name, bm, M, laid)  # M 300 on 16 experts: 38 tiles and more of 32 rows on the aligned grid


def test_duplicate_gets_the_last_slot():
    """A token that names an expert in several slots: ONE row, to the last of them (the in-tree sorter: a slot that
    depends on its kernel path); the rows' tokens, the tiles and the cut table are the base's."""
    A, B = plan_ops("gm_small", 16, "fp4")
    E, K = A.cfg.E, A.cfg.K
    gen = torch.Generator().manual_seed(11)
    for M in (8, 300, 2500):
        ids = subsets(M, E, K, gen)
        ids[0::3, K - 1] = ids[0::3, 0]
        ids[1::7, 1] = ids[1::7, 2]
        ids, tw = ids.to(DEV).contiguous(), torch.rand((M, K), generator=gen).to(DEV)
        a, b = planned(A, ids, tw, None, None, M), planned(B, ids, tw, None, None, M)
        assert a["dup"] > 0 and b["dup"] > 0
        for k in ("num_valid", "sorted_e", "cuts"):
            assert torch.equal(a[k], b[k]), (M, k)
        assert torch.equal(a["sorted_ids"] & 0xFFFFFF, b["sorted_ids"] & 0xFFFFFF)
        nv = int(b["num_valid"][0])
        tok, slot = (b["sorted_ids"][:nv] & 0xFFFFFF).long(), (b["sorted_ids"][:nv] >> 24).long()
        real = tok < M
        ex = b["sorted_e"].long().repeat_interleave(16)[real]
        idl = ids.long()
        assert torch.equal(idl[tok[real], slot[real]], ex)
        later = torch.zeros_like(idl, dtype=torch.bool)
        for s_ in range(K):
            for s2 in range(s_ + 1, K):
                later[:, s_] |= idl[:, s_] == idl[:, s2]
        assert not bool(later[tok[real], slot[real]].any()), "a row that is not the token's last slot of its expert"
        assert torch.equal(b["sorted_w"][:nv][real], tw.view(torch.int32)[tok[real], slot[real]])


# ------------------------------------------------------------------------------------------- 3. y
@pytest.fixture(scope="module")
def small():
    W = inputs.make_weights("gm_small", "mxfp4", seed=7)
    pk = inputs.preshuffle_mxfp4(W)
    kw = dict(H=W.H, I=W.I, E=W.E, K=W.K, w_dtype="fp4", packed=pk)
    for bm in (16, 32, 64, 128):
        detector(lambda bm=bm: Z.compile_only(Z.ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, w_dtype="fp4", BM=bm, plan_one=True), compute=False))
    return W, ZMoeOp(**kw, plan_one=False), ZMoeOp(**kw, plan_one=True)


@pytest.mark.parametrize("g", [None, 256, 7, 300])
@pytest.mark.parametrize("M,routing", [(300, "uniform"), (700, "zipf"), (1500, "uniform"), (2100, "zipf"), (4100, "uniform")])
def test_y_bits(small, M, routing, g):
    W, op0, op1 = small
    inp = inputs.make_inputs(M, routing, weights=W, seed=5)
    n0 = op1.plan_ones
    y0 = op0(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H))
    y1 = op1(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H))
    assert op0.status() == 0 and op1.status() == 0 and op1.plan_ones == n0 + 1 and op1.plan_fallbacks == 0
    assert torch.equal(y0.view(torch.int16), y1.view(torch.int16))
    verify(op1.build_for(M), inp, y1)


def test_y_bits_mask_queued_and_another_grid(small):
    W, op0, op1 = small
    M = 900
    inp = inputs.make_inputs(M, "uniform", weights=W, seed=9)
    mask = torch.zeros(W.E, dtype=torch.int32, device=DEV)
    mask[: W.E // 2 + 5] = 1  # (more than half: the unmasked height rule; routes to the others are dropped)
    ys = []
    for op in (op0, op1):
        y = op(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(M, W.H), expert_mask=mask)
        assert op.status() == 0
        ys.append(y)
    assert torch.equal(ys[0].view(torch.int16), ys[1].view(torch.int16))
    # queued: unchecked launches back to back, one finish()
    outs = {}
    for k, op in (("0", op0), ("1", op1)):
        outs[k] = [op(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(M, W.H), check=False) for _ in range(12)]
        op.finish()
        assert op.status() == 0
    assert all(torch.equal(a.view(torch.int16), b.view(torch.int16)) for a, b in zip(outs["0"], outs["1"]))
    # the plan for one grid, the compute launch at another (the plan tail remakes the cut table from sorted_ids)
    for g2 in (64, 257):
        ys = []
        for op in (op0, op1):
            z = op.build_for(M)
            z._buffers(M, 512)
            y = nan_y(M, W.H)
            z.plan(inp.topk_ids, inp.topk_w, None, 256)
            z.compute(inp.x, y, g2)
            z.finish()
            ys.append(y)
        assert torch.equal(ys[0].view(torch.int16), ys[1].view(torch.int16)), g2
    assert op1.plan_fallbacks == 0


# ------------------------------------------------------------------------------------------- 4. a plan that gives up
def test_fallback_when_the_flag_wait_gives_up(small):
    W, op0, _ = small
    op = ZMoeOp(H=W.H, I=W.I, E=W.E, K=W.K, w_dtype="fp4", packed=op0._first.w1 is not None and (op0._first.w1, op0._first.s1, op0._first.w2, op0._first.s2), plan_one=True)
    M = 600
    inp = inputs.make_inputs(M, "uniform", weights=W, seed=21)
    y0 = op0(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(M, W.H))
    z = op.build_for(M)
    y1 = op(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(M, W.H))
    assert z.plan_ones == 1 and z.plan_fallbacks == 0 and torch.equal(y0.view(torch.int16), y1.view(torch.int16))
    dead = {}
    detector(lambda: dead.setdefault("fn", Z.compile_plan_tail(z.cfg, z.cost, one=True, p1dead=0.0))._compile_only(*([0] * 11), 1, 1, 0, 1, 0, 1, torch.cuda.current_stream()))
    z.plan1 = dead["fn"]  # every flag wait gives up at once
    for k in (1, 2):
        y = op(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(M, W.H))
        assert op.status() == 0 and z.plan_fallbacks == k and z.plan1 is not None
        assert torch.equal(y0.view(torch.int16), y.view(torch.int16)), "the call planned again by the sorter's kernels"
    # more than one unchecked launch: finish() cannot tell which y is wrong
    op(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(M, W.H), check=False)
    op(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(M, W.H), check=False)
    with pytest.raises(RuntimeError, match="one-launch plan"):
        op.finish()
    assert op.status() == 0  # cleared: the op goes on
    y = op(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(M, W.H))  # the third fallback switches the one-launch plan off
    assert z.plan_fallbacks == 3 and z.plan1 is None and torch.equal(y0.view(torch.int16), y.view(torch.int16))
    n = z.plan_ones
    y = op(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(M, W.H))
    assert z.plan_ones == n and op.status() == 0 and torch.equal(y0.view(torch.int16), y.view(torch.int16))


# ------------------------------------------------------------------------------------------- 5. duplicate expert ids
@pytest.mark.parametrize("M,g", [(300, None), (300, 7), (1000, 256), (2500, None)])
def test_duplicate_ids(small, M, g):
    """Every token names expert 5 and expert 9 three times: found by the one-launch plan, the call recomputed with the
    weights added up (as without the flag: tests/kernel/test_argument_gaps_and_duplicates.py)."""
    W, _, op1 = small
    inp = dup_inputs(W, M, [DUP])
    z = op1.build_for(M)
    d0, n0 = z.dedups, z.plan_ones
    y = op1(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H))
    torch.cuda.synchronize()
    assert op1.status() == 0 and z.dedups == d0 + 1 and z.plan_ones == n0 + 2 and z.plan_fallbacks == 0
    close(inp, y, inp.reference())
    inp2 = inputs.make_inputs(M, "uniform", weights=W, seed=5)
    y2 = op1(inp2.x, inp2.topk_ids, inp2.topk_w, g=g, y=nan_y(M, W.H))
    verify(z, inp2, y2)
    assert op1.status() == 0 and z.dedups == d0 + 1
