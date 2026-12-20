"""Regression tests of four early defects.

  1. Under an expert_mask the weights are indexed by global expert id although the sorter emits local indices.
  2. Two launches of one process on two streams never leave y silently unwritten.  The default op serializes
     the launches of a process.  With ZMoe.serialize = False a flag-wait deadline can occur, and finish() must
     then relaunch and deliver the bits of the serial run.
  3. finish() relaunches after a deadline status and raises when a relaunch cannot help.
  4. A rejected configuration names the violated constraint.  Host and device share the schedule functions.

    python -m pytest tests/kernel/test_early_regressions.py
"""


import pytest
import torch

from support import inputs
from zmoe.kernel.zmoe import FLAG_STRIDE, ZMoe, ZMoeConfig, schedule, unit_range, writers, xcd_rank

pytestmark = pytest.mark.gpu

DEV = "cuda"
GS = [1, 2, 7, 64, 255, 256, 257, 1000]
inputs.SHAPES.setdefault("fix_mask", (16, 4, 1024, 256))  # E, K, H, I  (the shape that showed the mask defect)
inputs.SHAPES.setdefault("m2_small", (8, 2, 256, 512))


def nan_y(M, H):
    return torch.full((M, H), float("nan"), dtype=torch.bfloat16, device=DEV)


def bits(y):
    return y.view(torch.int16)


# ------------------------------------------------------------------------------------------- 1. expert_mask
@pytest.mark.parametrize("BM", [16, 32, 64])
def test_expert_mask_global_weights(BM):
    W = inputs.make_weights("fix_mask", "bf16", seed=77)
    op = ZMoe(ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=BM), W.Wg, W.Wu, W.W2)
    inp = inputs.make_inputs(53, "uniform", weights=W, seed=5)
    ids, w = inp.topk_ids.clone(), inp.topk_w
    masks = []
    for off in ([1, 4, 5, 11], [0, 2, 3, 15], [], list(range(1, 16))):  # the last one keeps only expert 0
        m = torch.ones(W.E, dtype=torch.int32, device=DEV)
        m[off] = 0
        masks.append(m)
    ids[3] = torch.tensor([1, 4, 5, 11], dtype=torch.int32, device=DEV)  # a token with every route dropped by mask 0
    for mi, mask in enumerate(masks):
        wm = w * mask[ids.long()].float()  # the formula: a masked expert contributes nothing
        ref = inputs.reference(inp.x, ids, wm, W.W1, W.W2)
        for g in GS:
            op(inp.x, ids, w, g=g)  # unmasked first: sorted buffers and rmeta hold stale entries of the dropped routes
            y = op(inp.x, ids, w, g=g, y=nan_y(inp.M, W.H), expert_mask=mask)
            m = inputs.compare(y, ref)
            assert not m["nan"] and m["n_bad"] == 0 and m["cos"] > 0.9999, (BM, mi, g, m)
            if mi == 0:
                assert float(y[3].float().abs().max()) == 0.0
    assert op.retries == 0


# ------------------------------------------------------------------------------------------- 2. two streams
@pytest.fixture(scope="module")
def dsv3_pair():
    W = inputs.make_weights("dsv3", "bf16", seed=0)
    cfg = ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=32)  # one workgroup per CU: the case that failed
    opA = ZMoe(cfg, W.Wg, W.Wu, W.W2)
    opB = ZMoe(cfg, W.Wg, W.Wu, W.W2, share=opA)
    A, B = inputs.make_inputs(64, "uniform", weights=W, seed=3), inputs.make_inputs(48, "uniform", weights=W, seed=4)
    yield opA, opB, A, B
    ZMoe.serialize = True


def _pair(opA, opB, A, B, gA, gB, reps, raw=False):
    """raw: the two COMPUTE launches are co-resident (no serialization).  The plans are made one after the other
    on an idle device: a plan next to another stream's compute launch is a separate hazard (the raw kernel had
    6 of 400 and 9 of 400 calls wrong), which is why the op always serializes."""
    refA = opA(A.x, A.topk_ids, A.topk_w, g=gA)
    refB = opB(B.x, B.topk_ids, B.topk_w, g=gB)
    assert inputs.compare(refA, A.reference())["cos"] > 0.9999 and inputs.compare(refB, B.reference())["cos"] > 0.9999
    s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
    r0 = opA.retries + opB.retries
    for rep in range(reps):
        ya, yb = nan_y(A.M, opA.cfg.H), nan_y(B.M, opB.cfg.H)
        if raw:
            ZMoe.serialize = True
            opA.plan(A.topk_ids, A.topk_w)
            opB.plan(B.topk_ids, B.topk_w)
            torch.cuda.synchronize()
            ZMoe.serialize = False
            with torch.cuda.stream(s1):
                opA.compute(A.x, ya, gA)
            with torch.cuda.stream(s2):
                opB.compute(B.x, yb, gB)
        else:
            with torch.cuda.stream(s1):
                opA(A.x, A.topk_ids, A.topk_w, g=gA, y=ya, check=False)
            with torch.cuda.stream(s2):
                opB(B.x, B.topk_ids, B.topk_w, g=gB, y=yb, check=False)
        opA.finish()
        opB.finish()
        assert torch.equal(bits(ya), bits(refA)) and torch.equal(bits(yb), bits(refB)), (gA, gB, rep)
        assert opA.status() == 0 and opB.status() == 0
    return opA.retries + opB.retries - r0


@pytest.mark.parametrize("gA,gB", [(1000, 512), (64, 257), (256, 256)])
def test_two_streams_default_is_serialized(dsv3_pair, gA, gB):
    ZMoe.serialize = True
    assert _pair(*dsv3_pair, gA, gB, reps=6) == 0  # no deadline can occur


@pytest.mark.parametrize("gA,gB", [(1000, 512), (64, 257)])
def test_two_streams_raw_recovers(dsv3_pair, gA, gB):
    try:  # co-resident compute launches: may deadlock until the deadline (measured: 3-7 of 10 at 1000:512)
        n = _pair(*dsv3_pair, gA, gB, reps=8, raw=True)
    finally:
        ZMoe.serialize = True
    print(f"\n  co-resident g=({gA},{gB}): {n} relaunches in 8 pairs, every output exact")


# ------------------------------------------------------------------------------------------- 3. finish()
@pytest.fixture(scope="module")
def small_w():
    return inputs.make_weights("m2_small", "bf16", seed=1)


def test_finish_relaunches_after_deadline_status(small_w):
    W = small_w
    op = ZMoe(ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=16), W.Wg, W.Wu, W.W2)
    inp = inputs.make_inputs(40, "uniform", weights=W, seed=1)
    ref = op(inp.x, inp.topk_ids, inp.topk_w, g=64)
    y = op(inp.x, inp.topk_ids, inp.topk_w, g=64, y=nan_y(inp.M, W.H), check=False)
    torch.cuda.synchronize()
    y.fill_(float("nan"))  # what a deadline leaves behind: unwritten y and the status word
    op.flags[0] = 1
    op.finish()
    assert op.retries == 1 and op.status() == 0 and torch.equal(bits(y), bits(ref))


def test_finish_raises_instead_of_returning_unwritten_y(small_w):
    W = small_w
    inp = inputs.make_inputs(40, "uniform", weights=W, seed=1)
    # deadline 0: every reducer that has to wait gives up at once, also in the relaunches
    op = ZMoe(ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=16, deadline_s=0.0), W.Wg, W.Wu, W.W2)
    with pytest.raises(RuntimeError, match="deadline"):
        op(inp.x, inp.topk_ids, inp.topk_w, g=64)
    assert op.retries == 2
    # several unchecked launches: the failed one cannot be identified -> raise without relaunch
    op2 = ZMoe(ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=16), W.Wg, W.Wu, W.W2)
    for _ in range(3):
        op2(inp.x, inp.topk_ids, inp.topk_w, g=64, check=False)
    torch.cuda.synchronize()
    op2.flags[0] = 1
    with pytest.raises(RuntimeError, match="3 unchecked launches"):
        op2.finish()
    assert op2.retries == 0


def test_h_scratch_is_sized_by_workers_not_by_g(small_w):
    """The h scratch holds one slot per (XCD, worker); idle launch ids (g beyond the units) cost no memory, and
    the slot of a workgroup does not move when g changes."""
    W = small_w
    cfg = ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=16)
    op = ZMoe(cfg, W.Wg, W.Wu, W.W2)
    inp = inputs.make_inputs(1, "uniform", weights=W, seed=1)
    ref = inp.reference()
    units = (inp.M * W.K // cfg.BM + min(W.E, inp.M * W.K)) * cfg.U  # upper bound of the units
    for g in (4096, 1000, 7, 4096):
        y = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(inp.M, W.H))
        m = inputs.compare(y, ref)
        assert not m["nan"] and m["n_bad"] == 0 and m["cos"] > 0.9999, (g, m)
        assert op._hcap == min(4096, units) and op.hs.numel() * 2 == cfg.XCDS * op._hcap * cfg.h_bytes


def test_epoch_wrap(small_w):
    W = small_w
    op = ZMoe(ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=16), W.Wg, W.Wu, W.W2)
    inp = inputs.make_inputs(40, "uniform", weights=W, seed=1)
    ref = op(inp.x, inp.topk_ids, inp.topk_w, g=64)
    # The counter wraps at ZMoeConfig.EMAX: 2^31 - 1, pinned here for every build without the column frontier.  A frontier
    # build (this file under ZMOE_FRONT=1) keeps a count in the same dword and wraps at 2^(31 - PBITS) - 1: started
    # at 2^31 - 2 it wrapped at the FIRST of the three launches and ended at epoch 3 (the constant
    # of this test, not the kernel).  Start one launch in front of the build's own limit: the default's 2^31 - 2 as before.
    assert op.cfg.EMAX == (2**31 - 1 if not op.cfg.frontier else (1 << (31 - op.cfg.PBITS)) - 1)
    op.epoch = op.cfg.EMAX - 1
    for _ in range(3):  # EMAX (2^31 - 1), wrap to 1, 2: the flags of the first launch (epoch 1) were cleared at the wrap
        y = op(inp.x, inp.topk_ids, inp.topk_w, g=64, y=nan_y(inp.M, W.H))
        assert torch.equal(bits(y), bits(ref))
    assert op.epoch == 2 and op.retries == 0 and int(op.flags[FLAG_STRIDE // 4 :].max()) == 2


# ------------------------------------------------------------------------------------------- 4. config, schedule
@pytest.mark.parametrize(
    "kw,msg",
    [
        (dict(H=200, I=128), "H = 200: must be a multiple of 64"),
        (dict(H=224, I=128), "H = 224: must be a multiple of 64"),
        (dict(H=96, I=64), "H = 96: must be a multiple of 64"),
        (dict(H=256, I=100), "I = 100: must be a multiple of 64"),
        (dict(H=256, I=96), "I = 96: must be a multiple of 64"),
        (dict(H=256, I=128, BM=48), "BM = 48"),
        (dict(H=320, I=128, w_dtype="fp4"), "H = 320, I = 128: fp4 weights need multiples of 128"),
        (dict(H=256, I=192, w_dtype="fp4"), "H = 256, I = 192: fp4 weights need multiples of 128"),
        (dict(H=256, I=128, w_dtype="fp8"), "fp8"),
    ],
)
def test_config_rejections_name_the_constraint(kw, msg):
    with pytest.raises(AssertionError, match=msg):
        ZMoeConfig(E=8, K=2, **kw)


def test_schedule_partitions_all_units():
    """Host view of the schedule (the same closed-form functions the device code traces)."""
    for n_tiles, U, g in [(8, 32, 256), (221, 32, 256), (629, 32, 1000), (3, 8, 7), (1, 2, 64), (257, 32, 257)]:
        T_, ge = n_tiles * U, max(1, min(g, n_tiles * U))
        sch = schedule(n_tiles, U, g)
        ranks = sorted(w for w, p in sch[:ge])
        assert ranks == list(range(ge)) and all(not p for _, p in sch[ge:])
        seen = []
        for w, pieces in sch[:ge]:
            u0, u1 = unit_range(w, T_, ge)
            units = [st * U + j for st, a, b in pieces for j in range(a, b)]
            assert units == list(range(u0, u1)) and len(units) in (T_ // ge, T_ // ge + 1)
            seen += units
            for st, a, b in pieces:
                wf, wl = writers(st, U, T_, ge)
                assert wf <= w <= wl
        assert sorted(seen) == list(range(T_))
        for bid in range(ge):  # ranks of one XCD are contiguous
            assert xcd_rank(bid, ge, 8) - xcd_rank(bid % 8, ge, 8) == bid // 8
