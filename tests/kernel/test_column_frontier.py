"""Column-frontier reduction (ZMoeConfig.frontier, on by default).

Every piece publishes how many 64-column groups of its partial are stored, and the reducers of a sorter-plan call
sum what all writers of their token rows have stored so far.  The tests check the configuration, the two static
checks on the final ISA of the seven default builds (compile only), the bits against the build without the
frontier on small and middle shapes and on DeepSeek-V3, delayed wavefronts, the epoch wrap, and a control on
data: progress words forged to "complete" make y wrong.

    python -m pytest tests/kernel/test_column_frontier.py
"""

import glob
import hashlib
import os
import re
import subprocess
import sys

import numpy as np
import pytest
import torch

from support import inputs
from zmoe.kernel import ktime
from zmoe.kernel.op import ZMoeOp
from zmoe.kernel.zmoe import TAG_VALUES, FLAG_STRIDE, ZMoe, ZMoeConfig
from test_any_grid import routed
from zmoe.kernel.checks import halfcopy
from zmoe.kernel.checks import ldschk

pytestmark = pytest.mark.gpu

DEV = "cuda"

NAN = float("nan")
GS = [1, 2, 3, 7, 64, 255, 256, 257, 1000]
SKEW8 = ("p", "s", "e", "g", "d", "r", "k")
S = dict(H=7168, I=2048, E=256, K=8)
# compute kernels of the final tag (the default builds), md5[:12] of the final ISA
FINAL = {("fp4", 16): "ec8c9a009ec4", ("fp4", 32): "3d9f6dddf051", ("fp4", 64): "ea0e4f317efd", ("fp4", 128): "cd9815b54009",
         ("bf16", 16): "e8ffcd91eff4", ("bf16", 32): "143a68abeeaa", ("bf16", 64): "b2e9956c2b63"}
inputs.SHAPES.setdefault("m2_small", (8, 2, 256, 512))
inputs.SHAPES.setdefault("cut_small", (16, 4, 256, 512))
inputs.SHAPES.setdefault("r11_mid", (16, 4, 2048, 512))  # E, K, H, I: 512 quads per token row, 2 - 4 down passes per piece


def same(a, b):
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


def call(op, inp, g, **kw):
    y = torch.full((inp.M, inp.H), NAN, dtype=torch.bfloat16, device=DEV)
    op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=y, **kw)
    torch.cuda.synchronize()
    return y


def test_config():
    assert ZMoeConfig(BM=128, w_dtype="fp4", **S).frontier is True  # on by default
    c = ZMoeConfig(BM=128, w_dtype="fp4", frontier=False, **S)
    assert c.frontier is False and c.kpass is False and c.EMAX == 2**31 - 1
    f = ZMoeConfig(BM=128, w_dtype="fp4", frontier=True, **S)
    assert f.PBITS == 7 and f.EMAX == 2**24 - 1 and f.NRB == 32 and f.slab_bytes == c.slab_bytes and f.lds_bytes == c.lds_bytes
    assert ZMoeConfig(H=256, I=512, E=8, K=2, frontier=True).PBITS == 3
    for bad in (dict(chain_on=True), dict(fit_on=True), dict(slab_q15=True), dict(bal_fb=True), dict(dump_h=True)):
        with pytest.raises(AssertionError):
            ZMoeConfig(BM=64, w_dtype="fp4", frontier=True, **S, **bad)
    with pytest.raises(AssertionError):
        ZMoeConfig(BM=64, w_dtype="fp4", kpass=True, **S)  # per-piece stamps: a ktime build


# ------------------------------------------------------------------------------------------- compile only
def _isa(tmp, kw):
    d = str(tmp)
    one = "import sys; m = __import__('zmoe.kernel.zmoe', fromlist=['x']); m.compile_only(m.ZMoeConfig(**eval(sys.argv[1])))"
    env = dict(os.environ, FLYDSL_DUMP_IR="1", FLYDSL_DUMP_DIR=d, FLYDSL_RUNTIME_ENABLE_CACHE="0")
    r = subprocess.run([sys.executable, "-c", one, repr(kw)], env=env, capture_output=True, text=True, timeout=1200)
    fs = [f for f in glob.glob(d + "/**/*final_isa.s", recursive=True) if not re.search(r"^zmoe_plan", open(f).read(), re.M)]
    assert len(fs) == 1, r.stderr[-1500:]
    return fs[0], hashlib.md5(open(fs[0]).read().encode()).hexdigest()[:12]


@pytest.mark.parametrize("dt,bm", [("fp4", 16), ("fp4", 32), ("fp4", 64), ("fp4", 128), ("bf16", 16), ("bf16", 32), ("bf16", 64)])
def test_static_checks(tmp_path, dt, bm):
    kw = dict(S, BM=bm, w_dtype=dt)
    f0, h0 = _isa(tmp_path / "off", dict(kw, **TAG_VALUES))  # the tag's values: the final kernel
    assert h0 == FINAL[dt, bm], ("frontier=False is no longer the final kernel (or the compiler changed)", dt, bm, h0)
    f, h = _isa(tmp_path / "on", dict(kw, **dict(TAG_VALUES, frontier=True)))
    txt = open(f).read()
    assert h != h0 and not re.search("atomic|cmpswap", txt, re.I)
    assert len(re.findall(r"buffer_store_dword\s.*\bsc1\b", txt)) > len(re.findall(r"buffer_store_dword\s.*\bsc1\b", open(f0).read()))  # the progress stores are there
    _, _, _, uses = halfcopy.analyse(f)
    assert not halfcopy.confirmed(uses), (dt, bm, h, "miscompile detector: DO NOT LAUNCH")
    bad, st = ldschk.check(f, dt == "fp4")
    assert st["dma"] > 100 and st["reads"] > 100 and st["barriers"] > 10, st
    assert not bad, (dt, bm, h, len(bad), [(b[0], b[1], b[2]) for b in bad[:5]])


# ------------------------------------------------------------------------------------------- small shapes
SMALL_CASES = [("uniform", 33), ("zipf", 40), ("one-expert", 50), ("uniform", 1), ("uniform", 3), ("empty", 20), ("ragged", 41), ("uniform", 700), ("zipf", 2000)]


@pytest.fixture(scope="module")
def small_bf16():
    return inputs.make_weights("m2_small", "bf16", seed=1)


@pytest.fixture(scope="module")
def small_fp4():
    W = inputs.make_weights("cut_small", "mxfp4", seed=3)
    return W, inputs.preshuffle_mxfp4(W)


@pytest.fixture(scope="module")
def mid_fp4():
    W = inputs.make_weights("r11_mid", "mxfp4", seed=5)
    return W, inputs.preshuffle_mxfp4(W)


@pytest.fixture(scope="module")
def mid_bf16():
    return inputs.make_weights("r11_mid", "bf16", seed=6)


MID_CASES = [("uniform", 300), ("zipf", 700), ("uniform", 3000)]


def _pair(W, bm, packed=None, **kw):
    base = dict(H=W.H, I=W.I, E=W.E, K=W.K, BM=bm)
    if packed is None:
        return ZMoe(ZMoeConfig(frontier=True, **base, **kw), W.Wg, W.Wu, W.W2), ZMoe(ZMoeConfig(frontier=False, **base), W.Wg, W.Wu, W.W2)
    return ZMoe(ZMoeConfig(frontier=True, w_dtype="fp4", **base, **kw), packed=packed), ZMoe(ZMoeConfig(frontier=False, w_dtype="fp4", **base), packed=packed)


def _soak(op, ref, W, cases, gs, reps=4):
    """Inputs A and B alternating on one op, back to back; the sorter plan (the frontier's): bit-equal to the default build."""
    n = 0
    for routing, M in cases:
        A, B = routed(W, routing, M, 1), routed(W, routing, M, 2)
        for g in gs:
            want = [call(ref, inp, g, direct=False) for inp in (A, B)]
            assert ref.status() == 0
            got = []
            for i in range(reps):
                inp = (A, B)[i % 2]
                y = torch.full((inp.M, inp.H), NAN, dtype=torch.bfloat16, device=DEV)
                op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=y, check=False, direct=False)  # back to back, no sync in between
                got.append(y)
            assert op.status() == 0, (routing, M, g, "status")
            op.finish()
            for i, y in enumerate(got):
                assert same(y, want[i % 2]), (op.cfg.BM, routing, M, g, i, int((y.view(torch.int16) != want[i % 2].view(torch.int16)).sum()))
                n += 1
    assert op.retries == 0 and op.fallbacks == 0
    return n


@pytest.mark.parametrize("bm", [16, 32, 64])
def test_bits_small_bf16(small_bf16, bm):
    op, ref = _pair(small_bf16, bm)
    assert _soak(op, ref, small_bf16, SMALL_CASES, GS) == len(SMALL_CASES) * len(GS) * 4


@pytest.mark.parametrize("bm", [16, 32, 64, 128])
def test_bits_small_fp4(small_fp4, bm):
    W, pk = small_fp4
    op, ref = _pair(W, bm, pk)
    _soak(op, ref, W, [("uniform", 37), ("uniform", 300), ("zipf", 700), ("balanced", 256), ("uniform", 3000), ("zipf", 2500)], GS)


@pytest.mark.parametrize("bm", [16, 64, 128])
def test_bits_mid_fp4(mid_fp4, bm):
    W, pk = mid_fp4
    op, ref = _pair(W, bm, pk)
    assert op.cfg.ncp(1) >= 2 and op.cfg.PBITS == 6
    _soak(op, ref, W, MID_CASES, GS)


@pytest.mark.parametrize("bm", [16, 64])
def test_bits_mid_bf16(mid_bf16, bm):
    op, ref = _pair(mid_bf16, bm)
    _soak(op, ref, mid_bf16, MID_CASES, GS)


def test_direct_plans_untouched(small_fp4):
    """A direct-plan call (M <= 256) of a frontier build runs the default reducers and publishes nothing: bit-equal, and
    no progress line is written."""
    W, pk = small_fp4
    op, ref = _pair(W, 16, pk)
    for M in (1, 5, 37, 200):
        inp = routed(W, "uniform", M, 3)
        for g in (None, 7, 256, 257):
            assert same(call(op, inp, g), call(ref, inp, g)), (M, g)
    cap = op._cap[1]
    assert int(op.flags.view(-1, FLAG_STRIDE // 4)[cap + 1 :, 0].abs().max()) == 0 and op.status() == 0 and op.retries == 0


# ------------------------------------------------------------------------------------------- DeepSeek-V3
@pytest.fixture(scope="module")
def dsv3_w():
    W = inputs.make_weights("dsv3", "mxfp4", seed=0)
    return W, inputs.preshuffle_mxfp4(W)


PTS = [(4096, "balanced", None, 128), (4096, "balanced", 257, 128), (2048, "replay:prefill", None, 128), (2048, "replay:prefill", 1000, 128), (2048, "replay:prefill", 7, 128),
       (1024, "uniform", 256, 64), (1024, "replay:prefill", None, 64), (512, "replay:prefill", None, 32), (300, "uniform", 257, 32), (600, "zipf", 64, 16)]


def test_bits_dsv3(dsv3_w):
    W, pk = dsv3_w
    kw = dict(H=W.H, I=W.I, E=W.E, K=W.K, w_dtype="fp4", packed=pk)
    ref, op, ops = ZMoeOp(**kw, **TAG_VALUES), ZMoeOp(frontier=True, **kw), ZMoeOp(frontier=True, shadow=("st", "rd", "sc"), **kw)
    for ci, (M, routing, g, bm) in enumerate(PTS):
        for s in range(2):
            inp = inputs.make_inputs(M, routing, W, 61 + 2 * ci + s)
            y0 = call(ref, inp, g, bm=bm)
            for o in (op, ops):
                for _ in range(2):
                    assert same(call(o, inp, g, bm=bm), y0), (M, routing, g, bm, o is ops)
    assert op.retries == 0 and ops.retries == 0 and ref.retries == 0 and op.fallbacks == 0 and ops.fallbacks == 0


@pytest.mark.parametrize("mask", [1, 14])
def test_skew(dsv3_w, mask):
    W, pk = dsv3_w
    kw = dict(H=W.H, I=W.I, E=W.E, K=W.K, w_dtype="fp4", packed=pk)
    ref, sk = ZMoeOp(**kw, **TAG_VALUES), ZMoeOp(frontier=True, wskew=(mask, 5, SKEW8), **kw)
    for ci, (M, routing, g, bm) in enumerate([(4096, "balanced", 256, 128), (2048, "replay:prefill", 257, 128), (300, "uniform", 257, 32), (600, "zipf", 64, 16)]):
        inp = inputs.make_inputs(M, routing, W, 81 + ci)
        y0 = call(ref, inp, g, bm=bm)
        for _ in range(2):
            assert same(call(sk, inp, g, bm=bm), y0), (mask, M, routing, g)
    assert sk.retries == 0 and sk.fallbacks == 0


# ------------------------------------------------------------------------------------------- liveness
@pytest.mark.parametrize("stall", [(3, 1, 300), (2, 0, 200), (5, 4, 2000), (2, 1, 600, 32)], ids=lambda s: "stall" + "-".join(map(str, s)))
def test_liveness_delayed(mid_fp4, stall):
    """Ranks that start late: by residue, and by blocks of ranks (32 = whole XCDs at g 256), so that reducers meet
    frontiers that stand in the middle of a piece.  A reducer waits for the writers of its rows only; work never waits;
    grids above the co-resident workgroups included."""
    W, pk = mid_fp4
    for bm in (16, 64):
        op, ref = _pair(W, bm, pk, stall=stall, deadline_s=1.0)
        for routing, M in (("zipf", 700), ("uniform", 3000)):
            inp = routed(W, routing, M, 4)
            for g in GS:
                y0 = call(ref, inp, g, direct=False)
                assert same(call(op, inp, g, direct=False), y0) and op.status() == 0 and op.retries == 0, (stall, bm, routing, M, g)
        del op, ref
    torch.cuda.empty_cache()


def test_epoch_wrap(mid_fp4):
    W, pk = mid_fp4
    op, ref = _pair(W, 16, pk)
    emax = op.cfg.EMAX
    assert emax == 2 ** (31 - op.cfg.PBITS) - 1
    A, B, C = routed(W, "uniform", 3000, 5), routed(W, "zipf", 2500, 6), routed(W, "uniform", 300, 7)
    ya, yb, yc = (call(ref, i, 256, direct=False) for i in (A, B, C))
    assert same(call(op, A, 256, direct=False), ya)  # epoch 1: every slab of A's plan gets "complete" words of epoch 1
    op.epoch = emax - 3
    for i in range(3):  # C touches few slabs up to the wrap: A's words of epoch 1 survive in the others
        assert same(call(op, C, 256, direct=False), yc)
    assert op.epoch == emax
    for i in range(4):  # the wrap (flag and progress lines cleared), then epochs 1, 2, .. again on B's plan
        assert same(call(op, B if i % 2 == 0 else A, 256, direct=False), yb if i % 2 == 0 else ya), i
    assert 1 <= op.epoch <= 8 and op.status() == 0 and op.retries == 0


def test_forged_progress_is_wrong(mid_fp4):
    """CONTROL.  Half of the ranks start 3 ms late; the slabs hold the partials of ANOTHER input; every progress line
    is forged to "complete" with the epoch of the launch to come.  The reducers of the ranks that are on time then sum
    slabs their writers have not written: y is wrong.  Without the forgery the same launches are right (asserted)."""
    W, pk = mid_fp4
    op, ref = _pair(W, 16, pk, stall=(2, 0, 3000), deadline_s=1.0)
    A, B = routed(W, "uniform", 3000, 8), routed(W, "uniform", 3000, 9)
    ya, yb = call(ref, A, 256, direct=False), call(ref, B, 256, direct=False)
    wrong = 0
    for i in range(4):
        inp, want = ((A, ya), (B, yb))[i % 2]
        assert same(call(op, inp, 256, direct=False), want), i  # right, with late ranks
    cap, pb, full = op._cap[1], op.cfg.PBITS, op.cfg.H // 64
    for i in range(4):
        inp, want = ((A, ya), (B, yb))[i % 2]
        torch.cuda.synchronize()
        op.flags.view(-1, FLAG_STRIDE // 4)[cap + 1 :, 0] = ((op.epoch + 1) << pb) | full
        wrong += not same(call(op, inp, 256, direct=False), want)
    assert wrong == 4, ("forged progress words no longer make y wrong: the tests of this file prove nothing", wrong)
    op.flags.view(-1, FLAG_STRIDE // 4)[cap + 1 :, 0] = 0
    assert same(call(op, A, 256, direct=False), ya)


def test_ktime_frontier(mid_fp4):
    """Stamped build, the ranks 128 .. 255 (XCDs 4-7 at g 256) 2 ms late: every reducer ends behind the late ranks' work;
    those that are on time themselves wait measurably (AUX1 = ticks in polls that found nothing new)."""
    W, pk = mid_fp4
    base = dict(H=W.H, I=W.I, E=W.E, K=W.K, BM=16, w_dtype="fp4")
    us = 2000
    op, ref = ZMoe(ZMoeConfig(frontier=True, ktime=True, stall=(2, 1, us, 128), **base), packed=pk), ZMoe(ZMoeConfig(**base, **TAG_VALUES), packed=pk)
    inp = routed(W, "uniform", 3000, 10)
    g = 256
    y0 = call(ref, inp, g, direct=False)
    for _ in range(3):
        assert same(call(op, inp, g, direct=False), y0)
    d = op.kt.decode()
    n = d["ns"][:g] / 1e3
    assert d["valid"][:g].all() and (d["xcc"][:g] == np.arange(g) % 8).all()
    wait = d["ticks"][:g, ktime.T_AUX1] * ktime.TICK_NS / 1e3
    rank = 32 * (np.arange(g) % 8) + np.arange(g) // 8
    early = rank < 128
    assert (n[early, ktime.T_WORK_END] < us).all() and (n[~early, ktime.T_WORK_END] > us).all()
    assert (n[:, ktime.T_RED_END] >= n[:, ktime.T_WORK_END]).all()
    # uniform routing: the rows of every reducer read late tiles, so every reducer that is on time waits for them
    assert (wait[early] > us / 4).sum() > 100 and (wait[~early] < us / 4).all(), (np.sort(wait[early])[:5], wait[~early].max())
    assert (n[early, ktime.T_RED_END] > us).all() and op.status() == 0 and op.retries == 0
