"""Tests of unwritten buffers, of rounding ties on the TP8 shape, and of one test session per GPU.

  - No launch reads a byte of an op's work buffers before something wrote it.  The first call of a fresh op whose
    buffers are filled with a pattern (support/poison.py) gives the bits of the op without the pattern.
  - The elements outside the tolerance on the DeepSeek-V3 TP8 shard are single rounding ties of h.
  - A test session takes a lock per GPU and a second session refuses to start (conftest.py).  ZMOE_POISON reaches
    a session.

    python -m pytest tests/kernel/test_poison_and_ties.py
"""

import os
import subprocess
import sys

import pytest
import torch

from support import inputs
from zmoe.kernel.zmoe import ZMoe, ZMoeConfig
from support import session as CT
from support import poison
from goal_matrix import FAR, TP8_DRAWS, explain_ties
from test_bf16_basics import tie_check
from test_any_grid import reference_from_kernel_h, routed

pytestmark = pytest.mark.gpu

DEV = "cuda"
inputs.SHAPES.setdefault("w4_small", (8, 2, 256, 512))


# ------------------------------------------------------------------------------------------- (b) TP8 ties
@pytest.fixture(scope="module")
def tp8():
    W = inputs.make_weights("dsv3_tp8", "mxfp4", seed=9)
    pk = inputs.preshuffle_mxfp4(W)
    mk = lambda **kw: ZMoe(ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=16, w_dtype="fp4", **kw), packed=pk)  # noqa: E731
    return W, mk(), mk(dump_h=True)


def _call(op, inp, g=256):
    y = torch.full((inp.M, op.cfg.H), float("nan"), dtype=torch.bfloat16, device=DEV)
    op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=y)
    assert op.status() == 0
    return y


OUTSIDE = {(257, 711): 1, (300, 709): 3, (1500, 702): 5, (1500, 708): 8, (1500, 709): 9}  # measured


@pytest.mark.parametrize("M,seed", TP8_DRAWS)
def test_tp8_uncleared_draws_are_single_ties(tp8, M, seed):
    """Five draws that an earlier tie check did not clear.  They failed with it (tie_check: '... token(s) ... are not cleared')."""
    W, op, _ = tp8
    inp = inputs.make_inputs(M, "uniform", weights=W, seed=seed)
    ref = inp.reference()
    y = _call(op, inp)
    assert inputs.compare(y, ref)["n_bad"] == OUTSIDE[(M, seed)]
    # the earlier filter leaves at least one token uncleared (this is the defect of the CHECK that was fixed)
    assert explain_ties(inp, y, ref, min_effect=None)[4] >= 1
    adj, why = tie_check(inp, y, ref)  # asserts: every token cleared, <= 4 flips per token, each within FAR of its tie
    assert inputs.compare(y, adj)["n_bad"] == 0, why
    _, nfl, ntok, far, failed = explain_ties(inp, y, ref)
    assert failed == 0 and nfl <= 2 * ntok and far <= 1e-4 < FAR, (nfl, ntok, far)  # measured: one flip per token (two in one), <= 2.5e-5 ulp


@pytest.mark.parametrize("M,seed", [(257, 711), (300, 709), (1500, 709)])
def test_tp8_inside_tolerance_with_the_kernels_h(tp8, M, seed):
    """Independent of the tie check: the kernel's own h (dump build) is within 0.51 bf16 ulp of the exact h, and y is
    inside the unchanged tolerance against the fp64 down projection of that h (so the down projection, its order over
    workgroups included, is not what puts the elements outside)."""
    W, op, oph = tp8
    inp = inputs.make_inputs(M, "uniform", weights=W, seed=seed)
    refk, worst = reference_from_kernel_h(oph, inp)  # asserts worst <= 0.51
    for g in (2, 64, 256):
        m = inputs.compare(_call(op, inp, g), refk)
        assert m["n_bad"] == 0 and not m["nan"], (g, m)


def _ties(inp, ref):
    """[M, K, I]: sign * ulp of the reference's rounding of h, distance of the exact h from its rounding tie (ulp), and
    the largest move of an element by a flip of the neuron in units of rms(ref)."""
    W, ids = inp.W, inp.topk_ids.long()
    xd = inp.x.double()
    gu = torch.stack([torch.einsum("mh,mih->mi", xd, W.W1[ids[:, s]].double()) for s in range(W.K)], 1)
    h = torch.nn.functional.silu(gu[..., : W.I]) * gu[..., W.I :]
    hb = h.float().to(torch.bfloat16).double()
    m, ex = torch.frexp(h.abs().clamp_min(1e-300))
    ulp = torch.ldexp(torch.ones_like(m), ex - 8)  # ulp of the binade of the exact h
    d = ((m * 256.0 - torch.floor(m * 256.0)) - 0.5).abs()
    w2max = torch.stack([W.W2[ids[:, s]].abs().amax(dim=1).double() for s in range(W.K)], 1)
    return torch.sign(h - hb) * ulp, d, inp.topk_w.double()[:, :, None] * ulp * w2max / ref.pow(2).mean().sqrt()


def _fake(inp, ref, step, where, ulps=1.0):
    """bf16 of the reference with neuron `where` = (t, s, j) moved by `ulps` ulp toward its other neighbor: exactly
    what a wrongly rounded h does to the row."""
    t, s, j = where
    y = ref.clone()
    y[t] += float(inp.topk_w[t, s]) * ulps * float(step[t, s, j]) * inp.W.W2[int(inp.topk_ids[t, s])][:, j].double()
    return y.float().to(torch.bfloat16)


def _first_outside(inp, ref, step, eff, mask, ulps=1.0):
    """The neuron of `mask` with the largest effect whose move by `ulps` ulp puts an element outside tolerance."""
    n1, n2 = eff.shape[1], eff.shape[2]
    for i in torch.argsort(torch.where(mask, eff, torch.zeros_like(eff)).flatten(), descending=True)[:200].tolist():
        w = (i // (n1 * n2), i // n2 % n1, i % n2)
        if not bool(mask[w]):
            break
        y = _fake(inp, ref, step, w, ulps)
        if inputs.compare(y, ref)["n_bad"]:
            return w, y
    raise AssertionError("no neuron of the mask moves an element outside tolerance")


def test_tie_check_still_rejects_what_is_not_a_tie(tp8):
    """The filter fix must not make the check accept more than ties.  On the shape where one flip is worth more than a
    tolerance: (0) a neuron AT its tie rounded the other way is accepted (the positive control); (1) a neuron far from
    its tie rounded the other way, (2) a neuron inside the candidate window but further than FAR from its tie, (3) an
    error that is no whole flip (half a flip of a neuron at its tie; three elements moved by three tolerances) are all
    rejected."""
    W, _, _ = tp8
    inp = inputs.make_inputs(256, "uniform", weights=W, seed=701)
    ref = inp.reference()
    rms = ref.pow(2).mean().sqrt()
    assert inputs.compare(ref.float().to(torch.bfloat16), ref)["n_bad"] == 0
    step, d, eff = _ties(inp, ref)
    # (0) a neuron at its tie whose flip puts elements outside: accepted
    w0, y = _first_outside(inp, ref, step, eff, d < FAR / 4)
    adj, why = tie_check(inp, y, ref)
    assert inputs.compare(y, adj)["n_bad"] == 0, why
    assert explain_ties(inp, y, ref)[1:] == (1, 1, float(d[w0]), 0)
    # (1) far from the tie
    w1, y = _first_outside(inp, ref, step, eff, (d > 0.05) & (d < 0.45))
    assert explain_ties(inp, y, ref)[4] == 1
    with pytest.raises(AssertionError):
        tie_check(inp, y, ref)
    # (2) inside the window, further than FAR: the flip is found; the distance limit refuses it
    w2, y = _first_outside(inp, ref, step, eff, (d > 10 * FAR) & (d < 0.03))
    _, nfl, _, far, failed = explain_ties(inp, y, ref)
    assert failed == 1 or far > FAR
    with pytest.raises(AssertionError):
        tie_check(inp, y, ref)
    # (3) no whole flip
    w3, y = _first_outside(inp, ref, step, eff, d < FAR / 4, 0.5)
    with pytest.raises(AssertionError):
        tie_check(inp, y, ref)
    y = ref.clone()
    y[5, 100:103] += 3 * (2 * 2.0 ** torch.floor(torch.log2(ref[5, 100:103].abs())) / 128 + 1e-3 * rms)
    y = y.float().to(torch.bfloat16)
    assert inputs.compare(y, ref)["n_bad"] == 3
    with pytest.raises(AssertionError):
        tie_check(inp, y, ref)


def test_tie_at_a_power_of_two_is_cleared():
    """A tie whose upper neighbor is a power of two (exact h just above 1.99609375, the midpoint of 1.9921875 and 2.0;
    the reference rounds to 2.0, the kernel to 1.9921875).  An earlier check measured the distance in the ulp
    of the ROUNDED value (2^-6 instead of 2^-7): 0.25 ulp 'from the tie', outside its window, never cleared; seen on
    the TP8 draws.  Synthetic fp64 weights: one token, two neurons, no GPU kernel."""
    import types

    f8 = dict(dtype=torch.float64, device=DEV)
    silu2 = float(torch.nn.functional.silu(torch.tensor(2.0, dtype=torch.float64)))
    for tie_h, kernel_h, far_ulp in ((1.99609375 * (1 + 1e-7), 1.9921875, 2.6e-5), (-0.998046875 * (1 + 2e-7), -0.99609375, 5.2e-5)):
        Wg = torch.tensor([[[2.0], [2.0]]], **f8)  # [E 1, I 2, H_in 1]; x = 1: gate 2 for both neurons
        Wu = torch.tensor([[[tie_h / silu2], [-1.7 / silu2]]], **f8)  # h = (tie_h, -1.7)
        a = torch.tensor([0.25, -0.1875, 0.375, 0.125, -0.25, 0.3125, 0.0625, -0.375], **f8)
        W2 = torch.stack([a, a * tie_h / 1.7 * torch.tensor([1.0, 1.001, 0.999, 1.002, 1.0, 0.998, 1.003, 1.0], **f8)], 1)[None]  # [1, 8, 2]: y is small
        W = types.SimpleNamespace(Wg=Wg, Wu=Wu, W2=W2, K=1)
        inp = types.SimpleNamespace(W=W, x=torch.ones(1, 1, **f8), topk_ids=torch.zeros(1, 1, dtype=torch.int32, device=DEV), topk_w=torch.ones(1, 1, dtype=torch.float32, device=DEV))
        h = torch.nn.functional.silu(Wg[0] @ inp.x[0]) * (Wu[0] @ inp.x[0])
        hb = h.float().to(torch.bfloat16).double()
        assert abs(float(hb[0])) in (2.0, 1.0) and float(hb[1]) == -1.703125  # the reference rounds the first neuron UP to a power of two
        ref = (W2[0] @ hb)[None, :]
        y = (W2[0] @ torch.tensor([kernel_h, float(hb[1])], **f8))[None, :].float().to(torch.bfloat16)
        assert inputs.compare(y, ref)["n_bad"] > 0
        assert explain_ties(inp, y, ref, min_effect=None)[4] == 1  # before: not cleared
        adj, nfl, ntok, far, failed = explain_ties(inp, y, ref)
        assert (nfl, ntok, failed) == (1, 1, 0) and 0.5 * far_ulp < far < 2 * far_ulp < FAR and inputs.compare(y, adj)["n_bad"] == 0
        tie_check(inp, y, ref)


# ------------------------------------------------------------------------------------------- (a) read before write
@pytest.fixture(scope="module")
def small_w():
    return inputs.make_weights("w4_small", "mxfp4", seed=1), inputs.make_weights("w4_small", "bf16", seed=1)


CASES = [("uniform", 33), ("uniform", 1), ("ragged", 41), ("uniform", 700), ("zipf", 2000)]  # token plan (route plan at M 1), sorter plans


_OPS = {}


def _fresh(op):
    """The state of a newly made op (ZMoe.__init__) on the same compiled kernels: the next call allocates every work
    buffer anew (flags zeroed, the rest torch.empty) and launches with epoch 1 and plan stamp 1."""
    torch.cuda.synchronize()
    assert op._pending == 0
    op._cap, op.flags, op.epoch, op._stamp, op._stamp_ok, op._tail_stamp = None, None, 0, 0, 0, 0
    op._mkey, op._route, op._last, op._dup_ids, op._emap = None, None, None, None, (None, None, None)
    op._lock_fit = {}  # lock_on: the remembered closed form per (M, g) (a new op has none; without lock_on it stays empty)
    op._plan_auto = None  # (hot_even): whether the last plan() was made for the rule's grid (a new op has no plan)
    return op


@pytest.mark.parametrize("pat", poison.PATTERNS)
@pytest.mark.parametrize("wd", ["mxfp4", "bf16"])
@pytest.mark.parametrize("BM", [16, 32, 64])
def test_first_call_of_a_fresh_op_reads_no_unwritten_buffer(small_w, BM, wd, pat):
    """The first launches of a FRESH op (new buffers, epoch 1, stamp 1) with every torch.empty buffer poisoned: the
    bits of the same calls on an op with ordinary buffers.  `one` is the first flag epoch and the first plan stamp.
    (One really new op per build; between the cases its state is put back to that of a new op, _fresh.)"""
    W = small_w[wd == "bf16"]
    if (BM, wd) not in _OPS:
        cfg = ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=BM, w_dtype="fp4" if wd == "mxfp4" else "bf16")
        _OPS[(BM, wd)] = ZMoe(cfg, packed=inputs.preshuffle_mxfp4(W)) if wd == "mxfp4" else ZMoe(cfg, W.Wg, W.Wu, W.W2)
    op = _OPS[(BM, wd)]
    for routing, M in CASES:
        A, B = routed(W, routing, M, 1), routed(W, routing, M, 2)
        for g in (2, 256, 257, 1000):
            _fresh(op)
            want = [_call(op, A, g).view(torch.int16).clone(), _call(op, B, g).view(torch.int16).clone(), _call(op, A, g).view(torch.int16).clone()]
            assert torch.equal(want[0], want[2]) and op.epoch == 3
            _fresh(op)
            with poison.poisoned(pat):
                got = [_call(op, A, g), _call(op, B, g), _call(op, A, g)]  # got[0]: the very first launch on poisoned buffers
            assert op.epoch == 3
            for k, (a, b) in enumerate(zip(got, want)):
                assert torch.equal(a.view(torch.int16), b), (routing, M, g, k, pat, int((a.view(torch.int16) != b).sum()))
    assert torch.empty is poison._empty


def test_fresh_state_is_the_state_of_a_new_op(small_w):
    """_fresh above against ZMoe.__init__: the fields a new op starts with."""
    W = small_w[0]
    cfg = ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=32, w_dtype="fp4")
    new, used = ZMoe(cfg, packed=inputs.preshuffle_mxfp4(W)), _OPS.get((32, "mxfp4")) or ZMoe(cfg, packed=inputs.preshuffle_mxfp4(W))
    _call(used, routed(W, "uniform", 700, 1), 256)
    _fresh(used)
    skip = {"kernel", "plan_tail", "w1", "s1", "w2", "s2", "_wptr", "cost", "retries", "fallbacks", "dedups", "wide_fallbacks"}  # compiled objects, weights, counters
    skip |= {"plan1", "plan_ones", "plan_fallbacks"}  # plan_one (on by default): one more compiled object and its counters
    skip |= {k for k in vars(used) if k not in vars(new)}  # buffers: made by the first call
    for k, v in vars(new).items():
        if k not in skip:
            assert vars(used)[k] == v or (v is None and vars(used)[k] is None), k


def test_poison_patterns_reach_the_gpu_buffers():
    with poison.poisoned("one"):
        t = torch.empty(7, dtype=torch.int32, device=DEV)
        f = torch.empty(4, dtype=torch.bfloat16, device=DEV)
    assert t.tolist() == [1] * 7 and f.view(torch.int16).tolist() == [1, 0, 1, 0]
    with poison.poisoned("nan"):
        assert bool(torch.isnan(torch.empty(5, dtype=torch.bfloat16, device=DEV)).all()) and bool(torch.isnan(torch.empty(3, dtype=torch.float32, device=DEV)).all())
    with poison.poisoned("ff"):
        assert torch.empty(3, dtype=torch.int32, device=DEV).tolist() == [-1] * 3
    assert torch.empty is poison._empty


def test_env_poison_is_installed():
    """In a session started with ZMOE_POISON (tests/conftest.py) torch.empty hands out poisoned GPU tensors."""
    how = os.environ.get("ZMOE_POISON")
    if not how:
        pytest.skip("ZMOE_POISON is not set")
    t = torch.empty(8, dtype=torch.int32, device=DEV)
    assert {"one": t.tolist() == [1] * 8, "ff": t.tolist() == [-1] * 8, "nan": bool(torch.isnan(t.view(torch.bfloat16)).all())}.get(how, True)
    assert torch.empty is not poison._empty


# ------------------------------------------------------------------------------------------- (a) one session per GPU
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def _session(extra_env, k="test_poison_patterns"):
    env = dict(os.environ, **extra_env)
    return subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", os.path.join(ROOT, "tests", "kernel", "test_poison_and_ties.py"), "-k", k],
                          cwd=ROOT, env=env, capture_output=True, text=True, timeout=600)


def test_second_session_on_the_same_gpu_is_refused():
    """This session holds the lock of its GPU: a second session on it refuses to start (a run once failed because it was a
    second session next to an earlier one); with ZMOE_SHARED_OK=1, or on another lock, it runs."""
    if os.environ.get("ZMOE_SHARED_OK") == "1":
        pytest.skip("the lock is switched off for this run")
    assert CT._GPU_LOCK is not None and str(os.getpid()) in open(CT.gpu_lock_path()).read()
    r = _session({})
    assert r.returncode == 4 and "need the GPU to themselves" in r.stderr + r.stdout and f"pid {os.getpid()}" in r.stderr + r.stdout, r.stdout[-2000:] + r.stderr[-2000:]
    r = _session({"ZMOE_SHARED_OK": "1"})
    assert r.returncode == 0 and "1 passed" in r.stdout, r.stdout[-2000:] + r.stderr[-2000:]


@pytest.mark.parametrize("pat", ["one", "ff", "nan"])
def test_poison_env_reaches_a_session(pat):
    """ZMOE_POISON=<pattern> really poisons a session's torch.empty (the suites rely on it)."""
    r = _session({"ZMOE_POISON": pat, "ZMOE_SHARED_OK": "1"}, "test_env_poison_is_installed")
    assert r.returncode == 0 and "1 passed" in r.stdout, r.stdout[-2000:] + r.stderr[-2000:]
