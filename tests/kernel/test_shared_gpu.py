"""The build for a shared GPU (ZMoeConfig.share_n) and the sorter with its added barrier, in one process.

share_n = N is the build for N Z-MoE launches on the device at the same time.  The tests check the configuration,
the results of the share_n builds on a small shape and on DeepSeek-V3, that the sorter with the barrier gives the
bits of FlyDSL's own sorter on an idle GPU, and that an expert id outside the range is never used as an address.

Two tests carry the marker two_process: they start a second Z-MoE process on the same GPU (support/pair.sh,
support/share.py).  With share_n = 2 in both processes no call may meet a deadline and every y must be right.  With
the default build no y may be wrong; a call may be relaunched, and it may raise after three attempts.

    python -m pytest tests/kernel/test_shared_gpu.py
"""

import os
import re
import subprocess

import pytest
import torch

from support import inputs
from zmoe.kernel import sorter as ZS
from zmoe.kernel.zmoe import ZMoe, ZMoeConfig
from test_any_grid import routed, verify

pytestmark = pytest.mark.gpu

DEV = "cuda"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
N = int(os.environ.get("ZMOE_SHARE_N", "200"))
GS = [1, 2, 7, 64, 255, 256, 257]
inputs.SHAPES.setdefault("m2_small", (8, 2, 256, 512))


def pair(script, name, a, b, tmo=900):
    """Run two processes on this GPU; -> the lines both printed."""
    env = dict(os.environ, TMO=str(tmo), TAILN="60")
    r = subprocess.run(["bash", os.path.join(HERE, "support", script), name, a, b], cwd=ROOT, env=env, capture_output=True, text=True, timeout=tmo + 120)
    out = r.stdout + r.stderr
    print(out[-6000:])
    assert "illegal memory access" not in out, "illegal memory access in a shared run"
    return out.splitlines()


def totals(lines, tag):
    t = [x for x in lines if x.startswith(f"[{tag}] TOTAL launches")]
    assert len(t) == 1, f"process {tag} did not finish: {[x for x in lines if x.startswith(f'[{tag}]')][-3:]}"
    return {k: int(v) for k, v in re.findall(r"(launches|ok|mismatching|raised|retries|fallbacks) (\d+)", t[0])}


# ---------------------------------------------------------------- this process alone
def test_share_n_config():
    kw = dict(H=7168, I=2048, E=256, K=8, BM=32, w_dtype="fp4")
    assert ZMoeConfig(**kw).rcap == 256 and ZMoeConfig(**kw).share_n == 1  # the default: reducers as ever
    assert [ZMoeConfig(share_n=n, **kw).rcap for n in (2, 4, 8, 16)] == [120, 56, 24, 8]
    for n in (2, 4, 8, 16):  # n launches: their waiting reducers never fill the 32 CUs of an XCD
        assert n * (ZMoeConfig(share_n=n, **kw).rcap // 8) <= 31
    with pytest.raises(AssertionError):
        ZMoeConfig(share_n=2, chain_on=True, **kw)
    with pytest.raises(AssertionError):
        ZMoeConfig(share_n=0, **kw)


@pytest.fixture(scope="module")
def small_w():
    return inputs.make_weights("m2_small", "bf16", seed=1)


@pytest.mark.parametrize("n", [2, 4])
@pytest.mark.parametrize("routing,M", [("uniform", 33), ("zipf", 40), ("uniform", 700), ("zipf", 2000)])
def test_share_n_small(small_w, n, routing, M):
    """A capped reduction is correct at every grid size, and repeats bit for bit (unchecked launches back to back)."""
    W = small_w
    op = ZMoe(ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=32, share_n=n), W.Wg, W.Wu, W.W2)
    A, B = routed(W, routing, M, 1), routed(W, routing, M, 2)  # the draws of test_any_grid.py::test_small
    for g in GS + [1000]:
        ys = []
        for i in range(8):
            inp = (A, B)[i % 2]
            y = torch.full((inp.M, W.H), float("nan"), dtype=torch.bfloat16, device=DEV)
            op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=y, check=False)
            ys.append(y)
        op.finish()
        assert op.retries == 0
        for k, inp in enumerate((A, B)):
            verify(op, inp, ys[k])
            for y in ys[k + 2 :: 2]:
                assert torch.equal(y.view(torch.int16), ys[k].view(torch.int16)), (g, k)


@pytest.fixture(scope="module")
def dsv3_w():
    W = inputs.make_weights("dsv3", "mxfp4", seed=0)
    return W, inputs.preshuffle_mxfp4(W)


@pytest.mark.parametrize("routing,M,bm", [("uniform", 64, 16), ("uniform", 300, 32), ("balanced", 1024, 64), ("balanced", 2048, 128)])
def test_share_n_dsv3(dsv3_w, routing, M, bm):
    """share_n = 2 on the real shape: in tolerance wherever the default build is (the same elements outside, if any:
    rounding ties of h do not depend on who reduces), status 0, no relaunch."""
    W, pk = dsv3_w
    kw = dict(H=W.H, I=W.I, E=W.E, K=W.K, BM=bm, w_dtype="fp4")
    op1 = ZMoe(ZMoeConfig(**kw), packed=pk)
    op2 = ZMoe(ZMoeConfig(share_n=2, **kw), share=op1)
    inp = inputs.make_inputs(M, routing, W, 3)
    ref = inp.reference()
    for g in (None, 64, 255, 256, 257):
        y1 = op1(inp.x, inp.topk_ids, inp.topk_w, g=g)
        y2 = op2(inp.x, inp.topk_ids, inp.topk_w, g=g)
        m1, m2 = inputs.compare(y1, ref), inputs.compare(y2, ref)
        assert not m2["nan"] and m2["n_bad"] <= m1["n_bad"] + 2 and m2["cos"] > 0.9999, (g, m1, m2)
    assert op2.retries == 0 and op2.status() == 0


@pytest.mark.parametrize("M,bm", [(300, 32), (1024, 64), (2049, 64), (4096, 128)])
def test_sorter_fix_bit_equal(dsv3_w, M, bm):
    """The patched sorter is in use and gives the plan and the y of the in-tree sorter, bit for bit (idle GPU)."""
    W, pk = dsv3_w
    assert ZMoe.sorter_fix and ZS.module() is not None and ZS.fixed, "the P23 patch did not apply to the in-tree sorter"
    op = ZMoe(ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=bm, w_dtype="fp4"), packed=pk)
    for routing, seed in (("uniform", 1), ("replay:prefill", 2)):
        inp = inputs.make_inputs(M, routing, W, seed)
        y1 = op(inp.x, inp.topk_ids, inp.topk_w)
        nv = int(op.num_valid[0].item())
        plan1 = [t[:nv].clone() for t in (op.sorted_ids, op.sorted_w)] + [op.sorted_e[: nv // bm].clone(), op.rmeta.clone()]
        try:
            ZMoe.sorter_fix = False
            y0 = op(inp.x, inp.topk_ids, inp.topk_w)
        finally:
            ZMoe.sorter_fix = True
        plan0 = [t[:nv] for t in (op.sorted_ids, op.sorted_w)] + [op.sorted_e[: nv // bm], op.rmeta]
        assert int(op.num_valid[0].item()) == nv and all(torch.equal(p, q) for p, q in zip(plan0, plan1))
        assert torch.equal(y0.view(torch.int16), y1.view(torch.int16))


def test_wild_expert_id_is_not_an_address(dsv3_w):
    """A sorter that leaves a tile's expert id unwritten (its P23 race on a shared GPU; here: written by hand) must not
    send the compute kernel to an address outside the weights: the plan tail makes every id an expert id.
    (lock_on=False: the production plan tail, launched by hand below with ITS arguments.  A lock_on build has no such
    launch: its plan_tail is the lock sorter and the cut table in one host call, and the lock sorter writes the tiles'
    expert ids itself.)"""
    W, pk = dsv3_w
    op = ZMoe(ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=32, w_dtype="fp4", lock_on=False), packed=pk)
    inp = inputs.make_inputs(300, "uniform", W, 5)
    y0 = op(inp.x, inp.topk_ids, inp.topk_w)
    nt = int(op.num_valid[0].item()) // 32
    good = op.sorted_e[:nt].clone()
    for wild in (0x7FFFFFFF, -5, W.E, 1 << 20):
        op.sorted_e[3] = wild
        op.sorted_e[nt - 1] = wild
        op._tail(0, 0, 256, (op.sorted_ids.numel() + 255) // 256)  # the plan tail of the same sorter output
        torch.cuda.synchronize()
        e = op.sorted_e[:nt]
        assert int(e.min()) >= 0 and int(e.max()) < W.E and int(e[3]) == 0 and int(e[nt - 1]) == 0
        assert torch.equal(torch.cat([e[:3], e[4 : nt - 1]]), torch.cat([good[:3], good[4 : nt - 1]]))
        y = torch.full_like(y0, float("nan"))
        op.compute(inp.x, y, None)  # runs to the end: no illegal access; the two tiles are computed with expert 0
        op.finish()
        assert not torch.isnan(y.float()).any()
    y1 = op(inp.x, inp.topk_ids, inp.topk_w)  # a fresh plan: the bits of before
    assert torch.equal(y1.view(torch.int16), y0.view(torch.int16))


# ---------------------------------------------------------------- two processes on this GPU


@pytest.mark.two_process
def test_two_zmoe_share_n():
    """No deadline by construction: unchecked launches of two processes, 20 queued at a time."""
    cases = "64:uniform:256,40:uniform:257:32,256:uniform:255:16,300:replay+prefill:257,1024:balanced:256,1024:uniform:1000,4096:balanced:256"
    lines = pair("pair.sh", "t_zz_share2", f"zmoe --cases {cases} --N {N} --check q --kw share_n=2", f"zmoe --cases {cases} --N {N} --check q --kw share_n=2 --seed 1")
    for tag in "AB":
        t = totals(lines, tag)
        assert t["mismatching"] == 0 and t["raised"] == 0 and t["retries"] == 0 and t["ok"] == t["launches"], (tag, t)


@pytest.mark.two_process
def test_two_zmoe_default_checked():
    """The default build next to another Z-MoE process: NEVER a wrong y.  A deadline is repaired by a relaunch when
    the relaunch gets through; it does not always (the partner's launches keep coming: with g > 256 every overlap
    deadlocks): the call then RAISES after three attempts.  Both counts are printed; share_n is the way to have none."""
    cases = "64:uniform:256,40:uniform:257:32,300:replay+prefill:257,1024:balanced:256,1024:uniform:1000,4096:balanced:256"
    lines = pair("pair.sh", "t_zz_default", f"zmoe --cases {cases} --N {N}", f"zmoe --cases {cases} --N {N} --seed 1")
    for tag in "AB":
        t = totals(lines, tag)
        assert t["mismatching"] == 0 and t["ok"] + t["raised"] == t["launches"], (tag, t)
        print(f"process {tag}: of {t['launches']} calls {t['retries']} relaunches after a deadline, {t['raised']} raised (deadline not repaired)")
