"""Tests of the kernel-argument gaps (ZMoeConfig.arg_gap), of duplicate expert ids and of the rounding-tie check.

  1. The register allocator can spill a merged kernel-argument register that is only partly defined
     (llvm/llvm-project#225054).  With the gaps no argument loads are merged.  The test checks which
     builds take them.
  2. With duplicate expert ids in a token (ZMoeConfig.dup_check) every plan gives the y of the fp64 reference and
     unchecked launches raise.  Distinct ids give the bits of the build without the check.
  3. tie_check (test_bf16_basics.py) rejects an element moved 2 ulp beyond the tolerance, a row moved by the flip
     of a neuron that is not at a tie, and a flip further than 1e-3 ulp from its tie.

    python -m pytest tests/kernel/test_argument_gaps_and_duplicates.py
"""

import pytest
import torch

from support import inputs
from zmoe.kernel import op as ZO
from zmoe.kernel.zmoe import ZMoeConfig
from goal_matrix import FAR
from test_decode_plans import nan_y
from test_bf16_basics import explain_h_flips, tie_check
from test_any_grid import verify
from test_mxfp4_weights import make_op

pytestmark = pytest.mark.gpu

DEV = "cuda"
inputs.SHAPES.setdefault("gm_small", (128, 8, 256, 512))
inputs.SHAPES.setdefault("m1_small", (8, 2, 256, 128))


# ------------------------------------------------------------------------------------------- 1. argument gaps
def test_gap_defaults():
    base = dict(H=7168, I=256, E=256, K=8, w_dtype="fp4")
    assert not ZMoeConfig(**base).GAP and ZMoeConfig(**base).dup_check  # the default build: no gaps
    for lever in ("slab_q15", "pass_cut"):
        assert ZMoeConfig(**base, **{lever: True}).GAP, lever
    assert not ZMoeConfig(**base, slab_q15=True, arg_gap=False).GAP and ZMoeConfig(**base, arg_gap=True).GAP


def close(inp, y, ref, mask=None):
    """The suites' acceptance against a given reference: every element inside the tolerance, or the ones outside are
    rounding ties of h (tie_check).  mask: the routes to disabled experts carry no weight."""
    m = inputs.compare(y, ref)
    if m["n_bad"] and not m["nan"]:
        ids, tw = inp.topk_ids, inp.topk_w
        if mask is not None:
            tw = tw * (mask[ids.long()] != 0).float()
        # the tie check has one candidate neuron per (token, slot): the slots of a token that name one expert share
        # their h, so they are ONE candidate with the summed weight (the first slot keeps the expert, the others none)
        eq = ids.unsqueeze(2) == ids.unsqueeze(1)
        first = ~(eq & torch.ones(ids.shape[1], ids.shape[1], dtype=torch.bool, device=ids.device).tril(-1)).any(2)
        inp = inputs.MoEInputs(inp.W, inp.M, inp.routing, inp.seed, inp.x, torch.where(first, ids, torch.full_like(ids, -1)), (eq.float() * tw.unsqueeze(1)).sum(2) * first)
        ref, _ = tie_check(inp, y, ref)
        m = inputs.compare(y, ref)
    assert not m["nan"] and m["n_bad"] == 0 and m["cos"] > 0.9999, m


def run_ok(op, inp, g, direct=None, mask=None, ref=None):
    y = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(inp.M, op.cfg.H), direct=direct, expert_mask=mask)
    torch.cuda.synchronize()
    assert op.status() == 0
    if ref is None:
        verify(op, inp, y)
    else:
        close(inp, y, ref, mask)
    return y


# ------------------------------------------------------------------------------------------- 2. duplicate expert ids
DUP = [5, 5, 9, 9, 9, 100, 101, 5]  # a row with duplicates: expert 5 three times, expert 9 three times


def dup_inputs(W, M, rows, seed=43):
    base = inputs.make_inputs(M, weights=W, seed=seed)
    ids = torch.tensor([rows[t % len(rows)] for t in range(M)], dtype=torch.int32, device=DEV)
    return inputs.MoEInputs(W, M, "dup", seed, base.x, ids, base.topk_w)


@pytest.fixture(scope="module", params=["mxfp4", "bf16"])
def small(request):
    W = inputs.make_weights("gm_small", request.param, seed=7)
    return W, {}


def small_op(small, bm=16, **kw):
    W, ops = small
    key = (bm, tuple(sorted(kw.items())))
    if key not in ops:
        ops[key] = make_op(W, bm, **kw)
    return ops[key]


@pytest.mark.parametrize("g", [1, 7, 256, 257, None])
@pytest.mark.parametrize("M,direct,fb,dd", [(2, None, 0, 0), (16, None, 1, 1), (16, False, 0, 1), (64, None, 1, 1), (300, None, 0, 1), (1000, None, 0, 1)])
def test_duplicate_ids(small, M, direct, fb, dd, g):
    """Every token names expert 5 and expert 9 three times.  The route plan (M 2) gives every route a row; the token
    plan refuses (status 2 -> sorter); the sorter keeps one row per (token, expert): found by the plan kernel, the
    call recomputed with the weights added up.  Wrong with status 0 before (err / tol 559 - 1327)."""
    W, _ = small
    op = small_op(small)
    inp = dup_inputs(W, M, [DUP])
    f0, d0 = op.fallbacks, op.dedups
    y = run_ok(op, inp, g, direct, ref=inp.reference())
    assert (op.fallbacks - f0, op.dedups - d0) == (fb, dd)
    # a call with distinct ids behind it: no recomputation, and nothing of the earlier one is left over
    inp2 = inputs.make_inputs(M, "uniform", weights=W, seed=5)
    f0, d0 = op.fallbacks, op.dedups
    y2 = op(inp2.x, inp2.topk_ids, inp2.topk_w, g=g, y=nan_y(M, W.H), direct=direct)
    verify(op, inp2, y2)
    assert op.status() == 0 and op.dedups == d0 and op.fallbacks == f0
    # ... and the duplicates again give the same bits
    y3 = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H), direct=direct)
    assert op.status() == 0 and torch.equal(y.view(torch.int16), y3.view(torch.int16))


@pytest.mark.parametrize("M", [40, 300])
def test_duplicate_ids_mixed_rows(small, M):
    """Only some tokens have duplicates, in different slots; one token names ONE expert in all its slots."""
    W, _ = small
    op = small_op(small)
    K = W.K
    rows = [list(range(10, 10 + K)), [3, 4, 5, 6, 7, 8, 9, 3], [20] * K, list(range(40, 40 + K)), [1, 2, 1, 2, 60, 61, 62, 63]]
    inp = dup_inputs(W, M, rows, seed=11)
    d0 = op.dedups
    run_ok(op, inp, 256, ref=inp.reference())
    run_ok(op, inp, None, ref=inp.reference())
    assert op.dedups == d0 + 2


def test_duplicate_ids_under_an_expert_mask(small):
    """Duplicates of a DISABLED expert are dropped routes: nothing to repair.  Duplicates of an enabled one are."""
    W, _ = small
    op = small_op(small)
    M = 300
    inp = dup_inputs(W, M, [DUP, [5, 9, 30, 31, 32, 33, 34, 35]], seed=12)
    for off, dd in (((5, 9), 0), ((100,), 1), ((9,), 1)):
        mask = torch.ones(W.E, dtype=torch.int32, device=DEV)
        mask[list(off)] = 0
        ref = inputs.reference(inp.x, inp.topk_ids, inp.topk_w * (mask[inp.topk_ids.long()] != 0), W.W1, W.W2)
        d0 = op.dedups
        run_ok(op, inp, 256, mask=mask, ref=ref)
        assert op.dedups - d0 == dd, (off, op.dedups - d0)


def test_duplicate_ids_unchecked_launches_raise(small):
    W, _ = small
    op = small_op(small)
    M = 300
    dup, ok = dup_inputs(W, M, [DUP]), inputs.make_inputs(M, "uniform", weights=W, seed=5)
    # one unchecked launch: repaired by finish()
    y = op(dup.x, dup.topk_ids, dup.topk_w, g=256, y=nan_y(M, W.H), check=False)
    assert op.status() == 16
    d0 = op.dedups
    op.finish()
    assert op.dedups == d0 + 1 and op.status() == 0
    close(dup, y, dup.reference())
    # two unchecked launches, the FIRST with duplicates: its plan is gone, finish() must raise (never a silent wrong y)
    op(dup.x, dup.topk_ids, dup.topk_w, g=256, y=nan_y(M, W.H), check=False)
    op(ok.x, ok.topk_ids, ok.topk_w, g=256, y=nan_y(M, W.H), check=False)
    with pytest.raises(RuntimeError, match="names an expert twice"):
        op.finish()
    # the op is usable again
    y = op(ok.x, ok.topk_ids, ok.topk_w, g=256, y=nan_y(M, W.H))
    verify(op, ok, y)
    assert op.status() == 0
    # check="next": the launch with duplicates is repaired at the start of the next call
    y = op(dup.x, dup.topk_ids, dup.topk_w, g=256, y=nan_y(M, W.H), check="next")
    d0 = op.dedups
    y2 = op(ok.x, ok.topk_ids, ok.topk_w, g=256, y=nan_y(M, W.H))
    assert op.dedups == d0 + 1
    close(dup, y, dup.reference())
    verify(op, ok, y2)


@pytest.mark.parametrize("M,routing", [(300, "uniform"), (1000, "zipf"), (64, "uniform")])
def test_dup_check_changes_no_bit(small, M, routing):
    """Distinct ids: the build with the check and the build without it (the earlier plan kernel) give the same y."""
    W, _ = small
    a, b = small_op(small), small_op(small, dup_check=False)
    inp = inputs.make_inputs(M, routing, weights=W, seed=9)
    d0 = a.dedups
    for g in (1, 64, 256, None):
        ya = a(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H), direct=False)
        yb = b(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H), direct=False)
        assert a.status() == 0 and b.status() == 0 and torch.equal(ya.view(torch.int16), yb.view(torch.int16))
    assert a.dedups == d0 and a.fallbacks + b.fallbacks >= 0


def test_duplicate_ids_half_slab_and_op(small):
    """Through ZMoeOp, and with a packed slab (the recomputation runs in the same build)."""
    W, _ = small
    if W.w_dtype != "mxfp4":
        pytest.skip("one weight format is enough")
    op = ZO.ZMoeOp(W.H, W.I, W.E, W.K, "fp4", packed=inputs.preshuffle_mxfp4(W))
    for M in (16, 300, 2000):
        inp = dup_inputs(W, M, [DUP])
        y = op(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(M, W.H))
        assert op.status() == 0
        close(inp, y, inp.reference())
    assert op.dedups == 3
    oph = small_op(small, slab_q15=True)
    inp = dup_inputs(W, 300, [DUP])
    y = oph(inp.x, inp.topk_ids, inp.topk_w, g=256, y=nan_y(300, W.H))
    m = inputs.compare(y, inp.reference())
    assert oph.status() == 0 and oph.dedups == 1 and not m["nan"] and m["rel_rms"] < 1.8e-3, m


# ------------------------------------------------------------------------------------------- 3. the tie check
@pytest.fixture(scope="module")
def tie_case():
    W = inputs.make_weights("m1_small", "bf16", seed=1)
    op = make_op(W, 16)
    inp = inputs.make_inputs(48, "uniform", weights=W, seed=4)
    y = op(inp.x, inp.topk_ids, inp.topk_w, g=7, y=nan_y(48, W.H))
    torch.cuda.synchronize()
    ref = inp.reference()
    assert op.status() == 0 and inputs.compare(y, ref)["n_bad"] == 0  # a clean case: nothing to explain
    return W, inp, y, ref


def tol(ref):
    rb = ref.float().to(torch.bfloat16).double()
    ulp = torch.pow(2.0, torch.floor(torch.log2(rb.abs().clamp_min(1e-30))) - 7)
    return rb, ulp, 2 * ulp + 1e-3 * ref.pow(2).mean().sqrt()


@pytest.mark.parametrize("pos", [(0, 0), (7, 100), (47, 255), (20, 31)])
@pytest.mark.parametrize("sign", [1, -1])
def test_tie_check_rejects_an_injected_error(tie_case, pos, sign):
    """One element moved to 2 bf16 ulp beyond the tolerance: not a rounding tie of h (a tie moves a whole row along a
    column of W2)."""
    W, inp, y, ref = tie_case
    rb, ulp, tl = tol(ref)
    y2 = y.clone()
    y2[pos] = (rb[pos] + sign * (tl[pos] + 2 * ulp[pos])).to(torch.bfloat16)
    assert inputs.compare(y2, ref)["n_bad"] == 1
    with pytest.raises(AssertionError):
        tie_check(inp, y2, ref)


def flipped_rows(W, inp, ref, lo, hi, want=3):
    """Outputs in which ONE neuron of one token is rounded to its other bf16 neighbor, the neuron's exact h being
    between lo and hi bf16 ulp from the rounding tie, and at least one element leaves the tolerance."""
    x, out = inp.x.double(), []
    for t in range(inp.M):
        for s in range(W.K):
            e = int(inp.topk_ids[t, s])
            h = torch.nn.functional.silu(W.Wg[e].double() @ x[t]) * (W.Wu[e].double() @ x[t])
            hb = h.float().to(torch.bfloat16).double()
            ulp = torch.pow(2.0, torch.floor(torch.log2(hb.abs().clamp_min(1e-30))) - 7)
            d = (((h - hb).abs() / ulp) - 0.5).abs()
            for j in ((d >= lo) & (d < hi)).nonzero()[:, 0].tolist():
                row = ref[t] + float(inp.topk_w[t, s]) * torch.sign(h - hb)[j] * ulp[j] * W.W2[e][:, j].double()
                y2 = ref.clone()
                y2[t] = row
                y2 = y2.float().to(torch.bfloat16)
                if inputs.compare(y2, ref)["n_bad"]:
                    out.append((y2, float(d[j])))
                    if len(out) == want:
                        return out
    return out


def test_tie_check_rejects_a_flip_that_is_not_a_tie(tie_case):
    """A neuron 0.05 - 0.45 ulp from its tie rounded the wrong way is a defect, not a tie: rejected by both checks."""
    W, inp, y, ref = tie_case
    cases = flipped_rows(W, inp, ref, 0.05, 0.45)
    assert cases, "no such neuron moves an element out of tolerance on this draw"
    for y2, d in cases:
        with pytest.raises(AssertionError):
            tie_check(inp, y2, ref)
        with pytest.raises(AssertionError):
            r, nf, nt = explain_h_flips(inp, y2, ref)
            assert inputs.compare(y2, r)["n_bad"] == 0


def test_tie_check_is_stricter_than_the_old_window(tie_case):
    """A neuron inside the old check's window (0.03 ulp) but further than FAR = 1e-3 ulp from its tie, rounded the
    other way: the least-squares check of the old suites accepted it; the direct check does not (fp32 accumulation
    moves h by about 1e-5 ulp, so such a flip is a wrong rounding)."""
    W, inp, y, ref = tie_case
    cases = flipped_rows(W, inp, ref, 5 * FAR, 0.03)
    assert cases, "no such neuron moves an element out of tolerance on this draw"
    old_accepts = 0
    for y2, d in cases:
        with pytest.raises(AssertionError):
            tie_check(inp, y2, ref)
        try:
            r, nf, nt = explain_h_flips(inp, y2, ref)
            old_accepts += inputs.compare(y2, r)["n_bad"] == 0
        except AssertionError:
            pass
    assert old_accepts == len(cases), "the old check accepted these (that is what this test documents)"


def test_tie_check_accepts_a_genuine_tie(tie_case):
    """A neuron within FAR of its tie rounded the other way IS accepted, and for that reason: one flip, the reported
    distance.  (Synthetic: the neuron's exact h is moved onto the tie through x is not possible, so the tie is
    made in the acceptance's own terms: the candidate nearest its tie on this draw, with FAR widened to reach it,
    must be cleared by exactly one flip at exactly its distance.)"""
    from goal_matrix import explain_ties

    W, inp, y, ref = tie_case
    cases = flipped_rows(W, inp, ref, 0.0, 0.03, want=40)
    assert cases
    y2, d = min(cases, key=lambda c: c[1])
    adj, nfl, ntok, far, failed = explain_ties(inp, y2, ref)
    assert not failed and nfl == 1 and ntok == 1 and abs(far - d) < 1e-9
    assert inputs.compare(y2, adj)["n_bad"] == 0


# Note on section 1: whether a given build meets the allocator defect depends on the whole register assignment.
# After a change of the kernel or the compiler, run the miscompile detector (zmoe.kernel.checks.halfcopy).
