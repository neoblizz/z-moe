"""Tests of the first form of the kernel (plan, fused worker and flag reduction) with bf16 weights.

The tolerance (support/inputs.py compare) is |y - bf16(ref)| <= 2 ulp_bf16(ref) + 1e-3 rms(ref), where ref is
the fp64 formula on the same bf16 inputs with h rounded to bf16.  The kernel accumulates in fp32, so against the
fp64 reference an output can land on the neighboring bf16 value.  The absolute term covers elements near zero.
An element outside the tolerance is accepted only when tie_check shows that it is one rounding tie of h.
Integer tests (act = "mul", small integer data) must be equal bit for bit.

    python -m pytest tests/kernel/test_bf16_basics.py
"""

import json
import os

import pytest
import torch

from support import inputs
from zmoe.kernel.zmoe import ZMoe, ZMoeConfig

pytestmark = pytest.mark.gpu

DEV = "cuda"
inputs.SHAPES.setdefault("m1_small", (8, 2, 256, 128))  # E, K, H, I


def run(op, x, ids, tw, g=1):
    y = torch.full((x.shape[0], op.cfg.H), float("nan"), dtype=torch.bfloat16, device=DEV)  # every element must be written
    op(x, ids, tw, g=g, y=y)
    torch.cuda.synchronize()
    assert op.status() == 0
    return y


def explain_h_flips(inp, y, ref, window=0.03):
    """The kernel accumulates gate/up in fp32, the reference in fp64.  Where the exact h sits within `window` ulp
    of a bf16 rounding tie the two can round h to neighboring bf16 values; ONE such flip moves a whole output
    row by  w * ulp(h_j) * W2[:, j]  (a large h_j gives > 1e-3 rms).  For every out-of-tolerance token, fit its
    residual (least squares) with flips of near-tie neurons only, require every coefficient to be 0 or 1 within
    0.35, and return the adjusted
    reference plus the number of flips used.  A real bug is not a 0/1 combination of near-tie flips.
    NOT used by the suites any more: tie_check below is.  Kept for the comparison of the two checks."""
    W, x, ids, tw = inp.W, inp.x.double(), inp.topk_ids, inp.topk_w
    rb = ref.float().to(torch.bfloat16).double()
    rms = ref.pow(2).mean().sqrt()
    ulp_y = torch.pow(2.0, torch.floor(torch.log2(rb.abs().clamp_min(1e-30))) - 7)
    bad_tokens = torch.unique(((y.double() - rb).abs() > 2 * ulp_y + 1e-3 * rms).nonzero()[:, 0]).tolist()
    adj, n_flips = ref.clone(), 0
    for t in bad_tokens:
        cols = []
        for s in range(ids.shape[1]):
            e = int(ids[t, s])
            if e < 0:
                continue
            h = torch.nn.functional.silu(W.Wg[e].double() @ x[t]) * (W.Wu[e].double() @ x[t])
            hb = h.float().to(torch.bfloat16).double()
            ulp = torch.pow(2.0, torch.floor(torch.log2(hb.abs().clamp_min(1e-30))) - 7)
            # flips too small to push an element out of tolerance are neither needed nor identifiable
            near = ((((h - hb).abs() / ulp) - 0.5).abs() < window) & (float(tw[t, s]) * ulp >= 2e-3 * rms / 0.3)
            j = near.nonzero()[:, 0]
            cols.append(W.W2[e][:, j].double() * (float(tw[t, s]) * torch.sign(h - hb)[j] * ulp[j])[None, :])
        A = torch.cat(cols, dim=1)
        c = torch.linalg.lstsq(A, (y[t].double() - ref[t])[:, None]).solution[:, 0]
        flips = torch.round(c)
        assert bool(((c - flips).abs() < 0.35).all()) and bool(((flips == 0) | (flips == 1)).all()), c
        adj[t] = ref[t] + A @ flips
        n_flips += int(flips.sum())
    return adj, n_flips, len(bad_tokens)


def tie_check(inp, y, ref):
    """Elements outside tolerance must be bf16 rounding ties of the intermediate h, checked DIRECTLY (the check of
    tests/kernel/goal_matrix.py): with at most 4 neurons per token rounded the other way EVERY element
    of the token is inside the unchanged tolerance, and every such neuron's exact h is within FAR (1e-3) bf16 ulp of
    its tie.  Replaces explain_h_flips above in this suite and in tests/kernel/test_any_grid.py: that one accepted a neuron up
    to 0.03 ulp from its tie and could reject a genuine tie (its least-squares coefficients must be within 0.35 of
    0 or 1, which correlated candidates break).  -> (adjusted reference, note).
    ZMOE_TIE_LOG=<file>: one JSON line per use with the verdict of BOTH checks."""
    from goal_matrix import FAR, explain_ties

    adj, nfl, ntok, far, failed = explain_ties(inp, y, ref)
    log = os.environ.get("ZMOE_TIE_LOG")
    if log:
        try:
            r_old, f_old, t_old = explain_h_flips(inp, y, ref)
            old = {"accepted": inputs.compare(y, r_old)["n_bad"] == 0 and f_old <= 4 * t_old, "flips": f_old, "tokens": t_old}
        except AssertionError:
            old = {"accepted": False, "flips": None, "tokens": None}
        new_ok = not failed and nfl <= 4 * ntok and far <= FAR and inputs.compare(y, adj)["n_bad"] == 0
        with open(log, "a") as f:
            f.write(json.dumps({"test": os.environ.get("PYTEST_CURRENT_TEST", "?"), "outside": inputs.compare(y, ref)["n_bad"], "old": old,
                                "new": {"accepted": new_ok, "flips": nfl, "tokens": ntok, "far_ulp": far, "not_cleared": failed}}) + "\n")
    assert not failed, f"{failed} of {ntok} token(s) with elements outside tolerance are not cleared by at most 4 rounding ties of h"
    assert nfl <= 4 * ntok and far <= FAR, f"{nfl} flips in {ntok} token(s); a flipped neuron is {far:.2e} bf16 ulp from its tie (limit {FAR})"
    return adj, f"explained by {nfl} bf16 rounding tie(s) of h in {ntok} token(s), at most {far:.1e} ulp from the tie"


def check(op, inp, g=1):
    y = run(op, inp.x, inp.topk_ids, inp.topk_w, g)
    ref = inp.reference()
    m = inputs.compare(y, ref)
    note = ""
    if m["n_bad"] and not m["nan"] and op.cfg.act == "silu":
        raw = m["n_bad"]
        ref, why = tie_check(inp, y, ref)
        m = inputs.compare(y, ref)
        note = f" [{raw} elements {why}]"
    print(f"\n  M={inp.M} g={g} BM={op.cfg.BM} {inp.routing}: {m}{note}")
    assert not m["nan"] and m["n_bad"] == 0 and m["cos"] > 0.9999, m
    return m


def with_routing(W, M, ids, seed=0, name="custom"):
    base = inputs.make_inputs(M, weights=W, seed=seed)
    ids = torch.as_tensor(ids, dtype=torch.int32, device=DEV).contiguous()
    return inputs.MoEInputs(W, M, name, seed, base.x, ids, base.topk_w)


# ------------------------------------------------------------------------------------------- small shape
@pytest.fixture(scope="module")
def small_w():
    return inputs.make_weights("m1_small", "bf16", seed=1)


@pytest.fixture(scope="module", params=[16, 32])
def small(request, small_w):
    W = small_w
    return ZMoe(ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=request.param), W.Wg, W.Wu, W.W2), W


@pytest.mark.parametrize("M", [1, 3, 16, 33])
def test_small_uniform(small, M):
    op, W = small
    check(op, inputs.make_inputs(M, "uniform", weights=W, seed=M))


@pytest.mark.parametrize("M", [1, 16, 33, 100])
def test_small_one_expert_and_empty(small, M):
    """Every token routes to experts 0 and 1: experts 2..7 are empty, both tiles lists are ragged for M % BM != 0."""
    op, W = small
    check(op, with_routing(W, M, [[0, 1]] * M, name="one-expert"))


@pytest.mark.parametrize("M", [5, 40])
def test_small_ragged(small, M):
    """Row counts 1 .. M per expert: expert e gets tokens t with t % (e + 1) == 0 style skew."""
    op, W = small
    ids = [[0, 1 + (t % 7)] if t % 3 else [7 - (t % 2), 3] for t in range(M)]
    check(op, with_routing(W, M, ids, name="ragged"))


def test_small_reuse_dirty_workspace(small):
    """Consecutive launches with different routing on the same op: stale rmeta / slab / flags must not leak."""
    op, W = small
    for M, r in ((33, "uniform"), (7, "zipf"), (33, "balanced"), (2, "uniform")):
        check(op, inputs.make_inputs(M, r, weights=W, seed=3))


@pytest.mark.parametrize("g", [2, 3, 7, 64, 255, 256])
def test_small_any_g_preview(small, g):
    """Not an M1 exit criterion: the same kernel at g > 1 (flag wait + equal line shares)."""
    op, W = small
    check(op, inputs.make_inputs(33, "uniform", weights=W, seed=5), g=g)
    check(op, inputs.make_inputs(1, "uniform", weights=W, seed=5), g=g)


# ------------------------------------------------------------------------------------------- exact diagnostics
H_, I_, E_, K_ = 256, 128, 8, 2


@pytest.fixture(scope="module", params=[16, 32])
def exact_cfg(request):
    return ZMoeConfig(H=H_, I=I_, E=E_, K=K_, BM=request.param, act="mul")


def _ref_mul(x, ids, tw, Wg, Wu, W2):
    y = torch.zeros(x.shape[0], H_, dtype=torch.float64, device=DEV)
    xd = x.double()
    for t in range(x.shape[0]):
        for s in range(ids.shape[1]):
            e = int(ids[t, s])
            h = (Wg[e].double() @ xd[t]) * (Wu[e].double() @ xd[t])
            assert h.abs().max() < 256  # integers exactly representable in bf16
            y[t] += float(tw[t, s]) * (W2[e].double() @ h)
    assert y.abs().max() < 2**24
    return y.float().to(torch.bfloat16)


def _routing(M, seed):
    g = torch.Generator().manual_seed(seed)
    ids = torch.stack([torch.randperm(E_, generator=g)[:K_] for _ in range(M)]).to(torch.int32).to(DEV)
    tw = torch.tensor([0.5, 1.0, 2.0])[torch.randint(0, 3, (M, K_), generator=g)].to(DEV)
    return ids, tw


@pytest.mark.parametrize("M", [1, 16, 33])
def test_all_ones(exact_cfg, M):
    """x = 1, Wg = Wu = 1/16, W2 = 1/64, weights 1: g = u = 16, h = 256, y = K * I * 256 / 64 = 1024 everywhere."""
    bf = torch.bfloat16
    Wg = torch.full((E_, I_, H_), 1 / 16, dtype=bf, device=DEV)
    W2 = torch.full((E_, H_, I_), 1 / 64, dtype=bf, device=DEV)
    op = ZMoe(exact_cfg, Wg, Wg, W2)
    ids, _ = _routing(M, M)
    y = run(op, torch.ones(M, H_, dtype=bf, device=DEV), ids, torch.ones(M, K_, device=DEV))
    assert torch.equal(y.float(), torch.full_like(y, K_ * I_ * 256 / 64).float())


@pytest.mark.parametrize("j", [None, 0, 17, 63, 64, 127])
def test_integer_exact(exact_cfg, j):
    """Small-integer data, h = gate * up: every sum is exact in fp32, so the output must be BITWISE equal.
    j = one neuron only (single neuron slice: checks the neuron -> h column -> W2 column mapping);
    None = all neurons."""
    g = torch.Generator().manual_seed(11)
    bf = torch.bfloat16
    sparse = lambda *s: (torch.randint(-1, 2, s, generator=g) * (torch.rand(*s, generator=g) < 8 / H_)).to(bf)  # noqa: E731
    Wg, Wu = sparse(E_, I_, H_), sparse(E_, I_, H_)
    W2 = torch.randint(-1, 2, (E_, H_, I_), generator=g).to(bf)
    if j is not None:
        keep = torch.zeros(I_, dtype=torch.bool)
        keep[j] = True
        Wg[:, ~keep] = 0
        Wg[:, j] = torch.randint(-1, 2, (E_, H_), generator=g).to(bf) * (torch.arange(H_) % 16 == 3)  # dense enough to be nonzero
        Wu[:, j] = torch.randint(1, 2, (E_, H_), generator=g).to(bf) * (torch.arange(H_) % 16 == 5)
        W2 = ((torch.arange(H_)[None, :, None] * 5 + torch.arange(I_)[None, None, :] + torch.arange(E_)[:, None, None]) % 7 - 3).to(bf)
    Wg, Wu, W2 = Wg.to(DEV), Wu.to(DEV), W2.to(DEV)
    op = ZMoe(exact_cfg, Wg, Wu, W2)
    for M in (1, 16, 33):
        x = torch.randint(-1, 2, (M, H_), generator=g).to(bf).to(DEV)
        ids, tw = _routing(M, 100 + M)
        ref = _ref_mul(x, ids, tw, Wg, Wu, W2)
        assert ref.abs().max() > 0
        y = run(op, x, ids, tw)
        assert torch.equal(y.float(), ref.float()), (j, M, (y.float() - ref.float()).abs().max())


# ------------------------------------------------------------------------------------------- DeepSeek-V3
@pytest.fixture(scope="module")
def dsv3_w():
    return inputs.make_weights("dsv3", "bf16", seed=0)


@pytest.fixture(scope="module", params=[16, 32])
def dsv3(request, dsv3_w):
    W = dsv3_w
    op = ZMoe(ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=request.param), W.Wg, W.Wu, W.W2)
    yield op, W
    del op
    torch.cuda.empty_cache()


@pytest.mark.parametrize("M", [1, 16, 64])
def test_dsv3_uniform(dsv3, M):
    op, W = dsv3
    check(op, inputs.make_inputs(M, "uniform", weights=W, seed=0))


def test_dsv3_one_expert_and_empty(dsv3):
    op, W = dsv3
    check(op, with_routing(W, 20, [[7, 0, 1, 2, 3, 4, 5, 255]] * 20, name="one-expert"))


@pytest.mark.parametrize("g", [64, 256])
def test_dsv3_any_g_preview(dsv3, g):
    """Not an M1 exit criterion."""
    op, W = dsv3
    check(op, inputs.make_inputs(64, "uniform", weights=W, seed=0), g=g)
    check(op, inputs.make_inputs(1, "uniform", weights=W, seed=0), g=g)
