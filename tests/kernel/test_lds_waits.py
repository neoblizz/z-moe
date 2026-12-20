"""Tests of ZMoeConfig.lds_sync (the MXFP4 sweeps wait for their LDS reads in the source) and of the static LDS check.

  test_static_lds_check   compiles the seven default builds without a launch and runs zmoe.kernel.checks.ldschk on the
                          final ISA: no violation.  The same builds with lds_sync=False (MXFP4) or ring_sync=False
                          (bf16) are compiled too, and the check must flag them.  The md5 of their ISA is pinned.
  test_ldschk_selftest    the rules of the check on short listings written by hand
  test_skew_k             the default build with wavefronts delayed at every K step: equal bit for bit; one case
                          is a control that also runs the build without the waits
  test_bit_equal_without_the_waits, test_zap   controls: builds without the waits, or with a debug load

    python -m pytest tests/kernel/test_lds_waits.py
"""

import os
import re
import subprocess
import sys

import pytest
import torch

from support import inputs
from zmoe.kernel.op import ZMoeOp
from zmoe.kernel.zmoe import TAG_VALUES, ZMoeConfig
from zmoe.kernel.checks import ldschk

pytestmark = pytest.mark.gpu

DEV = "cuda"

NAN = float("nan")
SKEW8 = ("p", "s", "e", "g", "d", "r", "k")
S = dict(H=7168, I=2048, E=256, K=8)
# compute kernels as they were before lds_sync (MXFP4) and before ring_sync (bf16), md5[:12] of the final ISA
MAIN = {("fp4", 16): "3f2591e454c4", ("fp4", 32): "edaee0a97c16", ("fp4", 64): "ff4e773987ff", ("fp4", 128): "14b2f4b48915",
        ("bf16", 16): "e8ffcd91eff4", ("bf16", 32): "143a68abeeaa", ("bf16", 64): "b2e9956c2b63"}


@pytest.fixture(scope="module")
def dsv3_w():
    W = inputs.make_weights("dsv3", "mxfp4", seed=0)
    return W, inputs.preshuffle_mxfp4(W)


def mk(W, pk, **kw):
    return ZMoeOp(H=W.H, I=W.I, E=W.E, K=W.K, w_dtype="fp4", packed=pk, **kw)


def run(op, inp, g, bm):
    y = torch.full((inp.M, inp.H), NAN, dtype=torch.bfloat16, device=DEV)
    op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=y, bm=bm)
    torch.cuda.synchronize()
    return y


def same(a, b):
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


def test_config():
    c = ZMoeConfig(BM=128, w_dtype="fp4", **S)
    assert c.lds_sync and c.sr_sync and c.ring_sync and c.wskew == () and c.xdbg == ()
    for gone in (("w0",), ("lg",), ("fw_post",), ("fw_none",), ("fthr",)):  # debug values that are not in the kernel any more
        with pytest.raises(AssertionError, match="xdbg ="):
            ZMoeConfig(BM=128, w_dtype="fp4", xdbg=gone, **S)


# ------------------------------------------------------------------------------------------- the static guard
def _isa(tmp, kw):
    """Final ISA of the compute kernel of a build, compiled in a fresh process (no launch) -> (path, md5[:12])."""
    import glob
    import hashlib

    d = str(tmp)
    one = "import sys; m = __import__('zmoe.kernel.zmoe', fromlist=['x']); m.compile_only(m.ZMoeConfig(**eval(sys.argv[1])))"
    env = dict(os.environ, FLYDSL_DUMP_IR="1", FLYDSL_DUMP_DIR=d, FLYDSL_RUNTIME_ENABLE_CACHE="0")
    r = subprocess.run([sys.executable, "-c", one, repr(kw)], env=env, capture_output=True, text=True, timeout=1200)
    fs = [f for f in glob.glob(d + "/**/*final_isa.s", recursive=True) if not re.search(r"^zmoe_plan", open(f).read(), re.M)]
    assert len(fs) == 1, r.stderr[-1500:]
    return fs[0], hashlib.md5(open(fs[0]).read().encode()).hexdigest()[:12]


@pytest.mark.parametrize("dt,bm", [("fp4", 16), ("fp4", 32), ("fp4", 64), ("fp4", 128), ("bf16", 16), ("bf16", 32), ("bf16", 64)])
def test_static_lds_check(tmp_path, dt, bm):
    kw = dict(S, BM=bm, w_dtype=dt)
    f, h = _isa(tmp_path / "new", kw)
    bad, st = ldschk.check(f, dt == "fp4")
    assert st["dma"] > 100 and st["reads"] > 100 and st["barriers"] > 10, st  # the parser saw the kernel
    assert not bad, (dt, bm, h, len(bad), [(b[0], b[1], b[2]) for b in bad[:5]])
    if dt == "fp4":
        assert st["dma_pending"] > 0 and st["pairs_other"] == 0, st  # (the operand reads of sub-steps 1 .. 3 stay in flight: by design)
        # fails before: the kernel without the waits
        f0, h0 = _isa(tmp_path / "off", dict(kw, lds_sync=False, **TAG_VALUES))
        assert h0 == MAIN[dt, bm], ("lds_sync=False is no longer the kernel before the waits (or the compiler changed)", h0)
        bad0, _ = ldschk.check(f0, True)
        assert bad0 and all(b[0] == "R1" for b in bad0), ("the check no longer flags the unhardened MXFP4 kernel", len(bad0))
    else:
        assert _isa(tmp_path / "tag", dict(kw, **TAG_VALUES))[1] == MAIN[dt, bm], ("lds_sync does not change a bf16 build (the tag's values)", h)
        # fails before: the bf16 kernel without ring_sync (slot reads pending at the slot's refill)
        f0, _ = _isa(tmp_path / "off", dict(kw, ring_sync=False, **TAG_VALUES))
        bad0, _ = ldschk.check(f0, False)
        assert bad0, "the check no longer flags the bf16 kernel without ring_sync"


def _chk(tmp_path, text, fp4=True):
    f = tmp_path / "k.s"
    f.write_text(text)
    return [(b[0], b[1]) for b in ldschk.check(str(f), fp4)[0]]


def test_ldschk_selftest(tmp_path):
    ring = "buffer_load_dwordx4 v16, s[20:23], s16 offen nt lds"
    chunk = "buffer_load_dwordx4 v16, s[20:23], s16 offen lds"
    # a slot read pending at a load: flagged; waited: clean; lgkmcnt(1) leaves the youngest pending
    assert _chk(tmp_path, f"ds_read_b128 v[30:33], v3\n{ring}\ns_waitcnt lgkmcnt(0)\ns_endpgm\n") == [("R1", 2)]
    assert _chk(tmp_path, f"ds_read_b128 v[30:33], v3\ns_waitcnt lgkmcnt(0)\n{ring}\ns_endpgm\n") == []
    assert _chk(tmp_path, f"ds_read_b128 v[30:33], v3\nds_read_b128 v[34:37], v3 offset:1024\ns_waitcnt lgkmcnt(1)\n{ring}\ns_endpgm\n") == [("R1", 4)]
    assert _chk(tmp_path, f"ds_read_b128 v[30:33], v3\ns_waitcnt vmcnt(2)\n{ring}\ns_endpgm\n") == [("R1", 3)]  # vmcnt does not wait for LDS
    # through a back edge: the read at the end of the body, the load at its top
    loop = f".LBB0_1:\n{ring}\nv_add_u32 v1, v1, v2\nds_read_b32 v7, v5 offset:16384\ns_cbranch_scc1 .LBB0_1\ns_waitcnt lgkmcnt(0)\ns_endpgm\n"
    assert _chk(tmp_path, loop) == [("R1", 2)]
    assert _chk(tmp_path, loop.replace("s_cbranch", "s_waitcnt lgkmcnt(0)\ns_cbranch")) == []
    # ... and from one path of a branch only
    br = f"ds_read_b32 v7, v5\ns_cbranch_scc0 .LBB0_2\ns_waitcnt lgkmcnt(0)\ns_barrier\n.LBB0_2:\n{ring}\ns_endpgm\n"
    assert _chk(tmp_path, br) == [("R1", 6)]
    # operand reads: MXFP4 sub-steps 1 .. 3 by their offset, or the second source of an MFMA; allowed at a ring load only
    mf = "v_mfma_f32_16x16x32_bf16 a[0:3], v[50:53], v[40:43], a[0:3]"
    assert _chk(tmp_path, f"ds_read_b128 v[40:43], v4 offset:4352\n{ring}\ns_waitcnt lgkmcnt(0)\n{mf}\ns_endpgm\n") == []
    assert _chk(tmp_path, f"ds_read_b128 v[40:43], v4 offset:4096\n{ring}\ns_waitcnt lgkmcnt(0)\n{mf}\ns_endpgm\n") == []
    assert _chk(tmp_path, f"ds_read_b128 v[50:53], v4 offset:4096\n{ring}\ns_waitcnt lgkmcnt(0)\n{mf}\ns_endpgm\n") == [("R1", 2)]  # a weight (first source)
    assert _chk(tmp_path, f"ds_read_b128 v[40:43], v4 offset:4352\n{chunk}\ns_waitcnt lgkmcnt(0)\n{mf}\ns_endpgm\n") == [("R2", 2)]
    assert _chk(tmp_path, f"ds_read_b128 v[40:43], v4 offset:4096\n{chunk}\ns_waitcnt lgkmcnt(0)\n{mf}\ns_endpgm\n", fp4=False) == []  # bf16: R2 not applied
    assert _chk(tmp_path, f"ds_read_b128 v[40:43], v4 offset:1024\n{ring}\ns_waitcnt lgkmcnt(0)\n{mf}\ns_endpgm\n", fp4=False) == []
    # a barrier does not complete a read
    assert _chk(tmp_path, "ds_read_b32 v7, v5\ns_barrier\ns_waitcnt lgkmcnt(0)\ns_endpgm\n") == [("R3", 2)]
    assert _chk(tmp_path, f"ds_read_b32 v7, v5\ns_barrier\n{ring}\ns_endpgm\n") == [("R3", 2), ("R1", 3)]
    # LDS stores do not use up the count of a wait (conservative)
    assert _chk(tmp_path, f"ds_read_b32 v7, v5\nds_write_b32 v5, v7\ns_waitcnt lgkmcnt(1)\n{ring}\ns_endpgm\n") == [("R1", 4)]


# ------------------------------------------------------------------------------------------------ on the GPU
PTS = [(64, "uniform", 255, 16), (16, "zipf", 7, 16), (1, "uniform", 256, 16), (300, "uniform", 257, 32), (40, "uniform", 2, 32),
       (1024, "uniform", 256, 64), (256, "zipf", 7, 64), (4096, "balanced", 256, 128), (2048, "replay:prefill", 257, 128)]


@pytest.mark.parametrize("mask", [1, pytest.param(14, marks=pytest.mark.controls)])
def test_skew_k(dsv3_w, mask):
    """The default build with the wavefronts of `mask` delayed 5 us behind every barrier and at the end of every K
    step of the MXFP4 sweeps (behind the read-ahead, in front of the wait and of the next step's first load): bit-equal
    at tile heights 16 and 128.  Mask 14, height 16 also on the kernel without the waits (lds_sync=False): bit-equal
    too (no race between wavefronts was there to fix)."""
    W, pk = dsv3_w
    ref, sk = mk(W, pk), mk(W, pk, wskew=(mask, 5, SKEW8))
    old = mk(W, pk, lds_sync=False, wskew=(mask, 5, SKEW8), **TAG_VALUES) if mask == 14 else None
    for ci, (M, routing, g, bm) in enumerate([p for p in PTS if p[3] in (16, 128)]):
        inp = inputs.make_inputs(M, routing, W, 81 + ci)
        y0 = run(ref, inp, g, bm)
        m = inputs.compare(y0, inp.reference())
        inp._ref.clear()
        assert not m["nan"] and m["n_bad"] <= 256, (M, routing, m)
        for _ in range(2):
            assert same(run(sk, inp, g, bm), y0), (mask, M, routing, g)
        if old is not None and bm == 16:
            assert same(run(old, inp, g, bm), y0), ("the kernel without the waits under skew", mask, M, routing, g)
    assert sk.retries == 0 and sk.fallbacks == 0 and ref.fallbacks == 0


@pytest.mark.controls
def test_bit_equal_without_the_waits(dsv3_w):
    """lds_sync=False is the kernel as it was before the waits (same final ISA: test_static_lds_check).  On an idle GPU the waits
    do not change a bit, at any tile height."""
    W, pk = dsv3_w
    new, old = mk(W, pk), mk(W, pk, lds_sync=False, **TAG_VALUES)
    for ci, (M, routing, g, bm) in enumerate(PTS):
        for s in range(2):
            inp = inputs.make_inputs(M, routing, W, 91 + 2 * ci + s)
            assert same(run(new, inp, g, bm), run(old, inp, g, bm)), (M, routing, g, bm)
    assert new.retries == 0 and old.retries == 0 and new.fallbacks == 0 and old.fallbacks == 0


@pytest.mark.controls
def test_zap(dsv3_w):
    W, pk = dsv3_w
    ref, zap, zapb = mk(W, pk), mk(W, pk, xdbg=("zap",)), mk(W, pk, xdbg=("zapb",))
    nb = 0
    for ci, (M, routing, g, bm) in enumerate([(64, "uniform", 255, 16), (128, "replay:decode", 257, 16), (4096, "balanced", 256, 128)]):
        inp = inputs.make_inputs(M, routing, W, 71 + ci)
        y0 = run(ref, inp, g, bm)
        for _ in range(3):
            assert same(run(zap, inp, g, bm), y0), ("lds_sync: a load of zeros behind the completed read changed y", M, routing)
            nb += not same(run(zapb, inp, g, bm), y0)
    assert nb >= 6, ("calibration: the load of zeros in front of the read no longer changes y: the zap build proves nothing", nb)


