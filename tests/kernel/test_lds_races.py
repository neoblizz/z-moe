"""Tests of the barrier and the wait that order LDS reads against asynchronous loads into LDS.

The design assumes that an LDS read that is issued but not waited for is not ordered against a younger
asynchronous load into the same bytes.  ZMoeConfig.sr_sync puts a barrier between the reads of the tile's row
table and the first load of the sweeps (token plan), and ZMoeConfig.ring_sync puts a wait between the reads of a
ring slot and the loads that refill it (bf16 sweeps).
  test_skew_every_barrier     the default build with some wavefronts delayed behind every barrier: equal bit for bit
  test_sr_race_skew           control: the build without sr_sync is wrong under the same delay
  test_bit_equal_without_the_barriers   control: on an idle GPU the barrier and the wait change no bit
  test_lds_read_vs_async_load   control: the reproducer support/lds_race.py, a kernel without Z-MoE that
                              issues the read and the load with no wait between them

    python -m pytest tests/kernel/test_lds_races.py
"""

import os
import re
import subprocess

import pytest
import torch

from support import inputs
from zmoe.kernel.op import ZMoeOp
from zmoe.kernel.zmoe import ZMoeConfig

pytestmark = pytest.mark.gpu

DEV = "cuda"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
NAN = float("nan")
SKEW_ALL = ("p", "s", "e", "g", "d", "r")


@pytest.fixture(scope="module")
def dsv3_w():
    W = inputs.make_weights("dsv3", "mxfp4", seed=0)
    return W, inputs.preshuffle_mxfp4(W)


@pytest.fixture(scope="module")
def bf_w():
    return inputs.make_weights("dsv3", "bf16", seed=0)


def mk(W, pk=None, **kw):
    if pk is None:
        return ZMoeOp(H=W.H, I=W.I, E=W.E, K=W.K, w_dtype="bf16", Wg=W.Wg, Wu=W.Wu, W2=W.W2, **kw)
    return ZMoeOp(H=W.H, I=W.I, E=W.E, K=W.K, w_dtype="fp4", packed=pk, **kw)


def run(op, inp, g, bm):
    y = torch.full((inp.M, inp.H), NAN, dtype=torch.bfloat16, device=DEV)
    op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=y, bm=bm)
    torch.cuda.synchronize()
    return y


def same(a, b):
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


def test_config():
    kw = dict(H=7168, I=2048, E=256, K=8, BM=16, w_dtype="fp4")
    c = ZMoeConfig(**kw)
    assert c.sr_sync and c.ring_sync and c.wskew == () and c.xdbg == ()
    with pytest.raises(AssertionError):
        ZMoeConfig(wskew=(16, 1, ("p",)), **kw)


CASES = [(64, "uniform", 255, 16), (128, "replay:decode", 257, 16), (256, "uniform", 255, 16)]


@pytest.mark.controls
def test_sr_race_skew(dsv3_w):
    """(a), alone and deterministic.  Wavefronts 1 - 3 sleep 30 us between the barrier behind the tile's row table and
    their reads of it; wavefront 0 goes on and loads the first K step of the gate weights over the table."""
    W, pk = dsv3_w
    ref, old, new = mk(W, pk), mk(W, pk, sr_sync=False, wskew=(14, 30, ("sr",))), mk(W, pk, wskew=(14, 30, ("sr",)))
    for ci, (M, routing, g, bm) in enumerate(CASES):
        for s in range(2):
            inp = inputs.make_inputs(M, routing, W, 41 + 3 * ci + s)
            y0 = run(ref, inp, g, bm)
            m = inputs.compare(y0, inp.reference())
            assert not m["nan"] and m["n_bad"] <= 64, (M, routing, m)
            for _ in range(3):
                assert same(run(new, inp, g, bm), y0), ("fixed kernel wrong under skew", M, routing, g)
                assert not same(run(old, inp, g, bm), y0), ("the kernel without the barrier is NOT wrong under skew: the test no longer detects the race", M, routing, g)
    assert new.retries == 0 and new.status() == 0


@pytest.mark.parametrize("mask", [1, 14])
@pytest.mark.parametrize("wd", ["fp4", "bf16"])
def test_skew_every_barrier(dsv3_w, bf_w, wd, mask):
    """The default build with the wavefronts of `mask` delayed 5 us behind EVERY barrier of the plan, the sweeps, the
    epilogues, the phase change, the drain and the reduction: bit-equal.  (A wavefront that is behind must not be able
    to change a result: a read or a write that relies on the wavefronts running in step would show here.)"""
    W, pk = dsv3_w if wd == "fp4" else (bf_w, None)
    ref, sk = mk(W, pk), mk(W, pk, wskew=(mask, 5, SKEW_ALL))
    for ci, (M, routing, g, bm) in enumerate(CASES + [(16, "zipf", 7, 16), (1, "uniform", 256, 16), (300, "uniform", 257, 32)]):
        inp = inputs.make_inputs(M, routing, W, 51 + ci)
        y0 = run(ref, inp, g, bm)
        for _ in range(2):
            assert same(run(sk, inp, g, bm), y0), (wd, mask, M, routing, g)
    # (fallbacks: before the barrier behind the route plan's error word, mask 1 gave status 2 in EVERY route-plan launch)
    assert sk.retries == 0 and sk.fallbacks == 0 and ref.fallbacks == 0


@pytest.mark.controls
@pytest.mark.parametrize("wd", ["fp4", "bf16"])
def test_bit_equal_without_the_barriers(dsv3_w, bf_w, wd):
    """sr_sync=False, ring_sync=False is the kernel as it was before the barrier and the wait.  On an idle GPU the
    two do not change a bit."""
    W, pk = dsv3_w if wd == "fp4" else (bf_w, None)
    new, old = mk(W, pk), mk(W, pk, sr_sync=False, ring_sync=False)
    pts = [(1, "uniform", None), (16, "zipf", 7), (40, "uniform", 257), (64, "uniform", 255), (128, "replay:decode", None), (256, "zipf", 1000),
           (300, "uniform", 256), (1024, "balanced", None)] + ([(2048, "replay:prefill", 257)] if wd == "fp4" else [])
    for ci, (M, routing, g) in enumerate(pts):
        inp = inputs.make_inputs(M, routing, W, 61 + ci)
        assert same(run(new, inp, g, None), run(old, inp, g, None)), (wd, M, routing, g)
    assert new.retries == 0 and old.retries == 0


@pytest.mark.controls
def test_lds_read_vs_async_load():
    """support/lds_race.py alone: `ds_read ; buffer_load ... lds` into the bytes being read, no wait between."""
    out = {}
    for g in (256, 2048):
        r = subprocess.run(["python", os.path.join(HERE, "support", "lds_race.py"), "--modes", "oob,wait,mem", "--iters", "2000", "--launches", "100", "--g", str(g)],
                           cwd=ROOT, capture_output=True, text=True, timeout=600)
        for ln in r.stdout.splitlines():
            m = re.search(r"XRACE mode (\w+): .*right (\d+), the younger load's bytes \(\w+\) (\d+), other (\d+)", ln)
            if m:
                out[(g, m.group(1))] = tuple(int(v) for v in m.groups()[1:])
                print(ln)
    assert len(out) == 6, out
    for g in (256, 2048):
        assert out[(g, "wait")][1:] == (0, 0), ("a read that was waited for is wrong", g, out)
        assert all(out[(g, m)][2] == 0 for m in ("oob", "mem")), out
    assert out[(256, "oob")][1] == 0 and out[(256, "mem")][1] == 0, ("one workgroup per CU, alone: wrong reads", out)
    assert out[(2048, "oob")][1] > 0 and out[(2048, "mem")][1] > 0, ("8 workgroups per CU: the unwaited read is no longer overtaken; the two barriers rest on this", out)


