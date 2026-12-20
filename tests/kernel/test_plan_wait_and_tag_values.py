"""The plan's flag wait, combinations of features, and the tagged kernel behind TAG_VALUES.

  1. The one-launch plan has one deadline verdict per workgroup: late wavefronts follow lane 0.
  2. Combinations of features that no other file builds together give the bits of the default build.
  3. ZMoeConfig(**TAG_VALUES) is the kernel of the first tag (zmoe-final) byte for byte, whatever the defaults are,
     and the defaults are the set that was measured.

    python -m pytest tests/kernel/test_plan_wait_and_tag_values.py
"""

import concurrent.futures
import tempfile

import pytest
import torch

from support import inputs
from zmoe.kernel import zmoe as Z
from zmoe.kernel.op import ZMoeOp
from zmoe.kernel.zmoe import ZMoe, ZMoeConfig
import test_plan_one as P
import test_plan_one_lock as PL
import test_column_frontier as F

pytestmark = pytest.mark.gpu

DEV = "cuda"
NAN = float("nan")
SHADOW = ("st", "rd", "sc")
S1 = SHADOW + ("u2", "lw", "bw", "fl", "sp")
OLD = dict(shadow=(), slab_blk=False, frontier=False, plan_one=False, nla=False, g1x=False, dp1=False, dpu=0, hot_even=False)  # the tagged kernel, named field by field
GRIDS = [1, 7, 255, 256, 257]
DEAD_S, LATE_US = 0.002, 6000  # the wait's deadline; the masked wavefronts enter the wait this long behind their clock read
inputs.SHAPES.setdefault("lock_small", (128, 8, 256, 512))


def same(a, b):
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


def run(op, inp, g, bm=None):
    y = torch.full((inp.M, inp.H), NAN, dtype=torch.bfloat16, device=DEV)
    op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=y, bm=bm)
    torch.cuda.synchronize()
    return y


# ------------------------------------------------------------------------------------------- 1. the plan wait
def _late_plan1(z, mask):
    """zmoe_plan1 of z's build with a 2 ms deadline; the wavefronts of `mask` enter the flag wait 6 ms behind their
    clock read (and sleep 6 ms behind every barrier): by their own clocks the deadline has passed when they enter."""
    d = {}
    P.detector(lambda: d.setdefault("fn", Z.compile_plan_tail(z.cfg, z.cost, one=True, p1dead=DEAD_S, p1skew=(mask, LATE_US, -1, 1)))._compile_only(
        *([0] * 11), 1, 1, 0, 1, 0, 1, torch.cuda.current_stream()))  # fmt: skip
    return d["fn"]


def _routes(M, E, K, seed):
    gen = torch.Generator().manual_seed(seed)
    return P.routing("uniform", M, E, K, gen).to(DEV).contiguous(), torch.rand((M, K), generator=gen).to(DEV)


@pytest.mark.parametrize("bm", [16, 64])
@pytest.mark.parametrize("mask", [2, 8, 14])
def test_p1_wait_late_wavefronts_follow_lane0(bm, mask):
    """Wavefronts other than lane 0's are late by their own clocks: the verdict is lane 0's (on time), nobody leaves,
    and the plan is the sorter's, whole buffer against whole buffer.  (In an earlier form of the wait those wavefronts gave up
    alone, their experts' rows were missing, and no status said so.)"""
    A, B = P.plan_ops("gm_small", bm, "fp4", deadline_s=2.0)  # (a key of its own: these two ops are not shared with test_plan_one)
    live, M = B.plan1, 600
    ids, tw = _routes(M, A.cfg.E, A.cfg.K, 40 + mask)
    try:
        B.plan1 = _late_plan1(B, mask)
        n0 = B.plan_ones
        for g in (None, 7, 300):
            a, b = P.planned(A, ids, tw, None, g, M), P.planned(B, ids, tw, None, g, M)
            diff = [k for k in a if k != "dup" and not torch.equal(a[k], b[k])]
            assert not diff and a["dup"] == 0 and b["dup"] == 0, (bm, mask, g, diff, b["dup"])
        assert B.plan_ones == n0 + 3
    finally:
        B.plan1 = live


@pytest.mark.parametrize("bm", [16, 64])
@pytest.mark.parametrize("mask", [1, 15])
def test_p1_wait_lane0_late_all_give_up(bm, mask):
    """Lane 0's wavefront is late (mask 1: alone; the other wavefronts are on time by their own clocks and their flags
    are all there): every wavefront of every workgroup gives up with it.  The plan says so (the negative epoch in the
    dup word = P1_FAIL, no rows for the compute launch) and not one row of it was laid: the buffers are untouched."""
    _, B = P.plan_ops("gm_small", bm, "fp4", deadline_s=2.0)
    live, M = B.plan1, 600
    ids, tw = _routes(M, B.cfg.E, B.cfg.K, 60 + mask)
    try:
        B.plan1 = _late_plan1(B, mask)
        n0 = B.plan_ones
        b = P.planned(B, ids, tw, None, None, M)
        assert B.plan_ones == n0 + 1 and b["dup"] < 0, (bm, mask, b["dup"])
        assert int(b["num_valid"][0]) == 0 and int(b["num_valid"][1]) == M
        for k in ("sorted_ids", "sorted_w", "rmeta"):
            assert bool((b[k] == P.PAT).all()), (bm, mask, k, "a wavefront went on and laid rows behind a wait that gave up")
    finally:
        B.plan1 = live
        B.flags[:2] = 0
        B._stamp_ok = B._stamp


@pytest.mark.parametrize("lock", [False, True], ids=["plan_one", "fused"])
def test_p1_wait_call(lock):
    """The same two cases through a whole call, plan_one alone and the fused plan (plan_one + lock_on): y has the bits
    of the build without plan_one; late wavefronts cost no fallback; a late lane 0 costs exactly one."""
    W = inputs.make_weights("lock_small", "mxfp4", seed=3)
    pk = inputs.preshuffle_mxfp4(W)
    kw = dict(H=W.H, I=W.I, E=W.E, K=W.K, BM=64, w_dtype="fp4", lock_on=lock, **{k: v for k, v in OLD.items() if k != "plan_one"})
    ref, op = ZMoe(ZMoeConfig(plan_one=False, **kw), packed=pk), ZMoe(ZMoeConfig(plan_one=True, **kw), packed=pk)
    P.detector(lambda: Z.compile_only(op.cfg, compute=False))
    assert op.cfg.P1 and op.cfg.LOCK == lock
    M = 1536
    inp = PL._inp(W, "zipf", M)
    call = lambda o: o(inp.x, inp.topk_ids, inp.topk_w, g=256, y=PL._nan(M, W.H), direct=False)  # noqa: E731
    y0 = call(ref)
    assert same(call(op), y0) and op.plan_ones == 1 and op.plan_fallbacks == 0
    op.plan1 = _late_plan1(op, 14)
    y = call(op)
    assert op.status() == 0 and op.plan_ones == 2 and op.plan_fallbacks == 0 and same(y, y0)
    if lock:
        PL._same_tables(op, ref)
    op.plan1 = _late_plan1(op, 1)
    y = call(op)
    assert op.status() == 0 and op.plan_fallbacks == 1 and same(y, y0), "planned again by the kernels of the build without plan_one"


# ------------------------------------------------------------------------------------------- 2. combinations
@pytest.fixture(scope="module")
def dsv3():
    W = inputs.make_weights("dsv3", "mxfp4", seed=0)
    pk = inputs.preshuffle_mxfp4(W)
    mk = lambda **kw: ZMoeOp(H=W.H, I=W.I, E=W.E, K=W.K, w_dtype="fp4", packed=pk, **dict(OLD, **kw))  # noqa: E731
    return W, mk, mk()


BITEQ = {"front_p1": (dict(frontier=True, plan_one=True), [(512, 32), (2048, 128)]),
         "full": (dict(shadow=S1, slab_blk=True, frontier=True, plan_one=True), [(512, 32), (1024, 64), (2048, 128)])}  # fmt: skip


@pytest.mark.parametrize("name", list(BITEQ))
def test_combined_bits(dsv3, name):
    """The frontier with the one-launch plan (alone, and in the whole bit-equal set) against the tagged kernel's op:
    bit-equal at every grid, every call twice (the second call of a frontier build meets the progress words of the
    first); every plan in one launch."""
    W, mk, ref = dsv3
    kw, pts = BITEQ[name]
    new = mk(**kw)
    for ci, (M, bm) in enumerate(pts):
        inp = inputs.make_inputs(M, "replay:prefill", W, 500 + ci)
        z = new.build(bm)
        assert z.cfg.P1 and z.cfg.frontier and not ref.build(bm).cfg.frontier and not ref.build(bm).cfg.P1
        n0 = z.plan_ones
        for g in GRIDS:
            y0 = run(ref, inp, g, bm)
            for _ in range(2):
                assert same(run(new, inp, g, bm), y0), (name, M, g, bm)
        assert z.plan_ones > n0 and z.plan_fallbacks == 0, (name, M, bm, z.plan_ones - n0)
    assert new.retries == 0 and ref.retries == 0 and new.fallbacks == ref.fallbacks


@pytest.mark.parametrize("name,kw", [("front_lock", dict(frontier=True)), ("slab_lock", dict(slab_blk=True))])
def test_combined_lock(dsv3, name, kw):
    """lock_on changes the plan (and the last bits of y where its rule locks); the frontier and the block-layout slab
    change neither: with lock_on each has the bits of the lock_on-only op, is as accurate against the fp64 reference as
    the tagged kernel's plan, and the rule did lock in some of the calls."""
    W, mk, _ = dsv3
    ref = mk(lock_on=False)  # the tagged kernel's plan, by name (the fixture's op takes lock_on from ZMOE_LEVERS when that forces it)
    lop, new = mk(lock_on=True), mk(lock_on=True, **kw)
    locked = 0
    for M, bm in ((1024, 64), (2048, 128)):
        inp = inputs.make_inputs(M, "replay:prefill", W, 13)
        fp = inp.reference()
        assert new.build(bm).cfg.LOCK and lop.build(bm).cfg.LOCK
        for g in GRIDS + [None]:
            yl, y0 = run(lop, inp, g, bm), run(ref, inp, g, bm)
            m0 = inputs.compare(y0, fp)  # the tagged kernel's plan: the accuracy to keep (the criteria of tests/kernel/test_lock_rule.py::test_dsv3)
            for _ in range(2):
                y = run(new, inp, g, bm)
                m = inputs.compare(y, fp)
                assert not m["nan"] and m["n_bad"] <= 100 and m["cos"] > 0.99999 and new.status() == 0, (name, M, g, m)
                assert m["n_bad"] <= m0["n_bad"] + 8 and abs(m["rel_rms"] - m0["rel_rms"]) < 2e-5, (name, M, g, m, m0)
                assert same(y, yl), (name, M, g, bm)
            locked += not same(yl, y0)
    assert locked > 0 and new.retries == 0 and lop.retries == 0


def test_combined_s1_kbytes(dsv3):
    """kbytes sweeps the narrow gate / up passes with the wavefronts splitting K (other last bits than the tag); the S1
    schedule changes no bit: S1 + kbytes has the bits of the kbytes-only op, inside the fp64 tolerance."""
    W, mk, ref = dsv3
    kop, new = mk(kbytes=True), mk(kbytes=True, shadow=S1)
    moved = 0
    for ci, (M, routing, bm) in enumerate([(64, "replay:decode", 16), (300, "uniform", 32), (512, "replay:prefill", 32)]):
        inp = inputs.make_inputs(M, routing, W, 700 + ci)
        fp = inp.reference()
        assert new.build(bm).cfg.KB and kop.build(bm).cfg.KB and new.build(bm).cfg.shadow == S1
        for g in GRIDS:
            yk = run(kop, inp, g, bm)
            for _ in range(2):
                y = run(new, inp, g, bm)
                m = inputs.compare(y, fp)
                assert not m["nan"] and m["n_bad"] == 0 and new.status() == 0, (M, routing, g, m)
                assert same(y, yk), (M, routing, g, bm)
            moved += not same(yk, run(ref, inp, g, bm))
    assert moved > 0 and new.retries == 0 and kop.retries == 0, "kbytes took none of its passes: the points test nothing"


# ------------------------------------------------------------------------------------------- 3. the tagged kernel
def test_old_values_are_the_tagged_kernel():
    """The four old values passed explicitly: the compute kernel of each of the 7 default builds is the final ISA of the
    tag zmoe-final byte for byte (md5), whatever the defaults are."""
    builds = sorted(F.FINAL)
    with tempfile.TemporaryDirectory(prefix="zmoe-tag-isa-") as tmp, concurrent.futures.ThreadPoolExecutor(len(builds)) as ex:
        got = list(ex.map(lambda b: F._isa(f"{tmp}/{b[0]}_{b[1]}", dict(F.S, BM=b[1], w_dtype=b[0], **OLD))[1], builds))
    assert dict(zip(builds, got)) == F.FINAL
    c = ZMoeConfig(BM=128, w_dtype="fp4", **F.S, **OLD)
    assert c.shadow == () and c.slab_blk is False and c.frontier is False and c.plan_one is False and not c.P1 and c.SBF == ()
    assert c.nla is False and not c.NLG  # (the deep one-unit ring is default-on in the fp4 h16 / h32 builds)
    assert c.g1x is False and c.dp1 is False  # (default-on with the gated chain)
    assert c.dpu == 0 and c.DPU == 0  # (4 by default where the build has the dpu chain)
    assert c.hot_even is False and not c.HOT  # (on by default where the one-launch plan can lay hot experts evenly)
    assert all(ZMoeConfig(BM=bm, w_dtype="fp4", **F.S, **OLD).hot_even is False for bm in (32, 64))
    assert OLD == Z.TAG_VALUES


def test_default_is_the_measured_set():
    """The default build is the set that was measured: the S1 schedule, the
    block-layout slab, the frontier and the one-launch plan = BITEQ["full"], which test_combined_bits holds against the tag."""
    for dt, bm in sorted(F.FINAL):
        d = ZMoeConfig(BM=bm, w_dtype=dt, **F.S)
        assert d == ZMoeConfig(BM=bm, w_dtype=dt, **F.S, **BITEQ["full"][0]), (dt, bm)
        assert d.shadow == S1 and d.SBF == ("sl32", "pr") and d.frontier is True and d.plan_one is True and d.P1
        # zero VGPR spills in every default build: the MXFP4 build of tile height 64 takes the accumulators' zero from one
        # register; no argument gaps anywhere; the old values name the tagged kernel, which has neither
        assert d.ZR == ((dt, bm) == ("fp4", 64)) and not d.GAP and d.zreg is None, (dt, bm)
        assert not ZMoeConfig(BM=bm, w_dtype=dt, **F.S, zreg=False).ZR and not ZMoeConfig(BM=bm, w_dtype=dt, **F.S, **OLD).ZR
    # where a member cannot be: the frontier (chain seams, a debug dump of h) is left out, the rest stays
    for kw in (dict(chain_on=True), dict(dump_h=True)):
        d = ZMoeConfig(BM=64, w_dtype="fp4", **F.S, **kw)
        assert d.frontier is False and d.shadow == S1 and d.SBF == ("sl32", "pr"), kw
