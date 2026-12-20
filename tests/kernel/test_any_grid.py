"""Tests of the kernel at any grid size g.  They cover the reduction without atomics and the repeatability of the
results, and they check that the ISA has no atomic instruction.

Every configuration (shape, tile height, routing, M, g) is launched ZMOE_REPS times (default 20), alternating two
inputs A and B of the same M on the same op.  In the timestamp build and in the DeepSeek-V3 cases with M >= 1024
and g < 64 it is launched at most 4 times.  A stale slab line, a stale flag or a reducer that ran before a writer
had finished then shows as a wrong or changing result:
  - the output is filled with NaN first, so every element must be written by the kernel,
  - the first output of A and of B is compared with the fp64 reference (with the tolerance of test_bf16_basics.py),
  - every later output must equal the first one of the same input bit for bit,
  - the status word must stay 0.
ZMOE_DSV3_BM="16,32" picks the tile heights of the DeepSeek-V3 cases.

    python -m pytest tests/kernel/test_any_grid.py
"""

import glob
import os
import re
import subprocess
import sys

import pytest
import torch

from support import inputs
from zmoe.kernel import ktime
from zmoe.kernel.zmoe import ZMoe, ZMoeConfig
from test_bf16_basics import tie_check, with_routing

pytestmark = pytest.mark.gpu

DEV = "cuda"
REPS = int(os.environ.get("ZMOE_REPS", "20"))
GS = [1, 2, 3, 7, 64, 255, 256, 257, 1000]
inputs.SHAPES.setdefault("m2_small", (8, 2, 256, 512))  # E, K, H, I: 8 units per tile


def reference_from_kernel_h(oph, inp):
    """fp64 reference that uses the kernel's own bf16 h (dump_h debug build; h does not depend on g).
    Checks h itself first: every h of a real row within 0.51 bf16 ulp (+ 2e-5 rms) of the exact fp64 h, i.e. the
    correctly rounded value or, at a rounding tie, its neighbor."""
    W, M, cfg = inp.W, inp.M, oph.cfg
    oph._buffers(M, 256)
    oph.hd.fill_(float("nan"))
    oph(inp.x, inp.topk_ids, inp.topk_w, g=256)
    nv = int(oph.num_valid[0].item())
    sid = oph.sorted_ids[:nv].long()
    tok, slot = sid & 0xFFFFFF, sid >> 24
    exp = oph.sorted_e[: nv // cfg.BM].long().repeat_interleave(cfg.BM)
    hk = oph.hd[:nv].double()
    real = tok < M
    assert int(real.sum()) == M * W.K and not torch.isnan(hk).any() and bool((hk[~real] == 0).all())
    assert bool((inp.topk_ids.long()[tok[real], slot[real]] == exp[real]).all())
    y = torch.zeros((M, W.H), dtype=torch.float64, device=DEV)
    worst, xd = 0.0, inp.x.double()
    for e in torch.unique(exp[real]).tolist():
        rows = (real & (exp == e)).nonzero()[:, 0]
        xe = xd[tok[rows]]
        h = torch.nn.functional.silu(xe @ W.Wg[e].double().T) * (xe @ W.Wu[e].double().T)
        ulp = torch.pow(2.0, torch.floor(torch.log2(h.abs().clamp_min(1e-30))) - 7)
        err = ((hk[rows] - h).abs() - 2e-5 * h.pow(2).mean().sqrt()) / ulp
        worst = max(worst, float(err.max()))
        wt = inp.topk_w.double()[tok[rows], slot[rows]]
        y.index_add_(0, tok[rows], wt[:, None] * (hk[rows] @ W.W2[e].double().T))
    assert worst <= 0.51, f"kernel h is {worst:.3f} bf16 ulp from the exact h"
    return y, worst


_HREF = {}


def verify(op, inp, y, oph=None):
    """Tolerance check against the fp64 formula.  Elements out of tolerance are accepted only if they are in
    tolerance against the same formula evaluated with the kernel's own (verified) bf16 h: a reference h within
    a hair of a rounding tie can round the other way, and one such flip moves a whole output row."""
    ref = inp.reference()
    m = inputs.compare(y, ref)
    note = ""
    if m["n_bad"] and not m["nan"]:
        raw = m["n_bad"]
        if oph is not None:
            if id(inp) not in _HREF:
                _HREF[id(inp)] = reference_from_kernel_h(oph, inp)
            ref, worst = _HREF[id(inp)]
            m = inputs.compare(y, ref)
            note = f" [{raw} elements out of tolerance against the reference-rounded h; 0 with the kernel's h (max {worst:.3f} ulp from exact)]"
        else:  # the direct tie check (tests/kernel/test_bf16_basics.py tie_check)
            ref, why = tie_check(inp, y, ref)
            m = inputs.compare(y, ref)
            note = f" [{raw} elements {why}]"
    assert not m["nan"] and m["n_bad"] == 0 and m["cos"] > 0.9999, m
    return m, note


def soak(op, A, B, g, reps=REPS, oph=None):
    """reps launches, A and B alternating; returns metrics of A."""
    ys = []
    for i in range(reps):
        inp = (A, B)[i % 2]
        y = torch.full((inp.M, op.cfg.H), float("nan"), dtype=torch.bfloat16, device=DEV)
        op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=y, check=False)  # back to back, no sync in between
        ys.append(y)
    assert op.status() == 0, "flag wait hit the deadline"
    op.finish()
    out = None
    for k, inp in enumerate((A, B)):
        mine = ys[k::2]
        if not mine:
            continue
        m, note = verify(op, inp, mine[0], oph)
        for i, y in enumerate(mine[1:]):
            assert torch.equal(y.view(torch.int16), mine[0].view(torch.int16)), f"repeat {i + 1} of input {k} differs"
        if k == 0:
            out = m
            print(f"\n  M={inp.M} g={g} BM={op.cfg.BM} {inp.routing} x{reps}: cos={m['cos']:.7f} max_abs={m['max_abs']:.4g}{note}")
    return out


# ------------------------------------------------------------------------------------------- routing families
_CACHE = {}


def routed(W, name, M, seed):
    key = (id(W), name, M, seed)
    if key not in _CACHE:
        _CACHE[key] = _routed(W, name, M, seed)
    return _CACHE[key]


def _routed(W, name, M, seed):
    E, K = W.E, W.K
    if name in ("uniform", "zipf", "balanced"):
        return inputs.make_inputs(M, name, weights=W, seed=seed)
    if name == "one-expert":  # all tokens on the same K experts: K tiles lists, all other experts empty
        ids = [[(seed + s * 3) % E for s in range(K)]] * M
    elif name == "empty":  # only 3 * K of the experts are ever used (E >= 3K) or every second one
        pool = list(range(1, E, 2)) if E < 3 * K else [(7 * i + seed) % E for i in range(3 * K)]
        ids = [[pool[(t * (s + 1) + s) % len(pool)] for s in range(K)] for t in range(M)]
        ids = [r if len(set(r)) == K else pool[:K] for r in ids]
    elif name == "ragged":  # row counts from 1 to M per expert: every row-block residue appears
        ids = []
        for t in range(M):
            r = [0] + [1 + ((t * (s + 1) + seed) % (E - 1)) for s in range(1, K)] if t % 3 else list(range(E - K, E))
            ids.append(r if len(set(r)) == K else list(range(K)))
    else:
        raise ValueError(name)
    return with_routing(W, M, ids, seed=seed, name=name)


# ------------------------------------------------------------------------------------------- small shape
SMALL_CASES = [  # (routing, M)
    ("uniform", 33),
    ("zipf", 40),
    ("one-expert", 50),
    ("uniform", 1),  # M = 1
    ("uniform", 3),  # M * K = 6 routes < g
    ("empty", 20),
    ("ragged", 41),
    ("uniform", 700),  # T ~ 730 units: g = 257 is not clamped
    ("zipf", 2000),  # T ~ 2000 units: g = 1000 is not clamped, pieces of 1-2 units
]


@pytest.fixture(scope="module")
def small_w():
    return inputs.make_weights("m2_small", "bf16", seed=1)


@pytest.fixture(scope="module", params=[16, 32, 64])
def small(request, small_w):
    W = small_w
    return ZMoe(ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=request.param), W.Wg, W.Wu, W.W2), W


@pytest.mark.parametrize("g", GS)
@pytest.mark.parametrize("routing,M", SMALL_CASES)
def test_small(small, routing, M, g):
    op, W = small
    soak(op, routed(W, routing, M, 1), routed(W, routing, M, 2), g)


def test_small_g_sequence_same_op(small):
    """Grid sizes interleaved on one op and one input: flags / slabs of a launch with another g must not leak."""
    op, W = small
    A = routed(W, "uniform", 200, 5)
    first = {}
    for rep in range(4):
        for g in (1000, 3, 256, 257, 1, 64, 7, 255, 2):
            y = torch.full((A.M, op.cfg.H), float("nan"), dtype=torch.bfloat16, device=DEV)
            op(A.x, A.topk_ids, A.topk_w, g=g, y=y)
            torch.cuda.synchronize()
            assert op.status() == 0
            if g not in first:
                verify(op, A, y)
                first[g] = y
            assert torch.equal(y.view(torch.int16), first[g].view(torch.int16)), (rep, g)


def test_small_integer_exact_any_g():
    """Integer data, h = gate * up: every partial and every sum is exact, so ALL grid sizes must give the same
    bits as the reference (the split of a tile into pieces and the slab summation order cannot matter)."""
    H, I, E, K = 256, 512, 8, 2  # noqa: E741
    gen = torch.Generator().manual_seed(7)
    bf = torch.bfloat16
    sparse = lambda *s: (torch.randint(-1, 2, s, generator=gen) * (torch.rand(*s, generator=gen) < 8 / H)).to(bf)  # noqa: E731
    Wg, Wu = sparse(E, I, H).to(DEV), sparse(E, I, H).to(DEV)
    W2 = (torch.randint(-1, 2, (E, H, I), generator=gen) * (torch.rand(E, H, I, generator=gen) < 0.25)).to(bf).to(DEV)
    for BM in (16, 32, 64):
        op = ZMoe(ZMoeConfig(H=H, I=I, E=E, K=K, BM=BM, act="mul"), Wg, Wu, W2)
        for M in (1, 37, 300):
            x = torch.randint(-1, 2, (M, H), generator=gen).to(bf).to(DEV)
            ids = torch.stack([torch.randperm(E, generator=gen)[:K] for _ in range(M)]).to(torch.int32).to(DEV)
            tw = torch.tensor([0.5, 1.0, 2.0])[torch.randint(0, 3, (M, K), generator=gen)].to(DEV)
            ref = torch.zeros(M, H, dtype=torch.float64, device=DEV)
            for t in range(M):
                for s in range(K):
                    e = int(ids[t, s])
                    h = (Wg[e].double() @ x[t].double()) * (Wu[e].double() @ x[t].double())
                    assert h.abs().max() < 256
                    ref[t] += float(tw[t, s]) * (W2[e].double() @ h)
            assert 0 < ref.abs().max() < 2**24
            ref = ref.float().to(bf)
            for g in GS:
                y = torch.full((M, H), float("nan"), dtype=bf, device=DEV)
                op(x, ids, tw, g=g, y=y)
                torch.cuda.synchronize()
                assert op.status() == 0
                assert torch.equal(y.float(), ref.float()), (BM, M, g, (y.float() - ref.float()).abs().max())


def test_small_ktime(small_w):
    """Timestamp build (compile-time switch): same results, one valid record per workgroup, ordered stamps."""
    W = small_w
    op = ZMoe(ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=16, ktime=True), W.Wg, W.Wu, W.W2)
    A, B = routed(W, "uniform", 700, 1), routed(W, "zipf", 700, 2)
    for g in (1, 7, 256, 257, 1000):
        soak(op, A, B, g, reps=4)
        d = op.kt.decode()
        n = d["ns"][:g]
        assert d["valid"][:g].all() and (d["wg"][:g] == torch.arange(g).numpy()).all()
        assert (n[:, ktime.T_WORK_END] >= n[:, ktime.T_START]).all() and (n[:, ktime.T_RED_END] >= n[:, ktime.T_WORK_END]).all()
        R = max(1, min(g, 256, A.M * W.H // 32))  # one reducer per 64 B output line, at most one per CU (was one per 32 lines)
        waited = ~torch.isnan(torch.from_numpy(n[:, ktime.T_AUX0]))
        assert int(waited.sum()) == R and bool(waited[g - R :].all()), "exactly the last R launch ids wait and reduce"
        assert (d["xcc"][:g] == torch.arange(g).numpy() % 8).all()  # launch id -> XCD


# ------------------------------------------------------------------------------------------- no atomics
def test_no_atomics_in_isa(tmp_path):
    """Dump LLVM IR and final ISA of the DeepSeek-V3 kernel (BM 16 and 32, with and without timestamps) and grep."""
    here = os.path.dirname(os.path.abspath(__file__))
    pat = re.compile(r"atomic|cmpxchg|cmpswap|atomicrmw", re.I)
    for bm in (16, 32):
        for kt in (0, 1):
            d = tmp_path / f"bm{bm}_kt{kt}"
            env = dict(os.environ, FLYDSL_DUMP_IR="1", FLYDSL_DUMP_DIR=str(d), FLYDSL_RUNTIME_ENABLE_CACHE="0")
            subprocess.run(
                [sys.executable, os.path.join(here, "support", "isa_dump.py"), str(bm), str(kt)],
                env=env, check=True, capture_output=True, timeout=600,
            )  # fmt: skip
            isa = glob.glob(str(d / "zmoe" / "*final_isa*")) + glob.glob(str(d / "zmoe_plan" / "*final_isa*"))
            ll = glob.glob(str(d / "zmoe" / "*llvm_ir*")) + glob.glob(str(d / "zmoe_plan" / "*llvm_ir*"))
            assert len(isa) == 2 and len(ll) >= 2, (isa, ll)
            for f in isa + ll:
                txt = open(f).read()
                hits = [ln for ln in txt.splitlines() if pat.search(ln)]
                assert not hits, (f, hits[:5])
            body = open([f for f in isa if "/zmoe/" in f][0]).read()
            assert "v_mfma" in body and "sc1" in body  # it is the real kernel, with device-scope stores


# ------------------------------------------------------------------------------------------- DeepSeek-V3
DSV3_BM = [int(b) for b in os.environ.get("ZMOE_DSV3_BM", "16,32").split(",")]
DSV3_CASES = [
    ("uniform", 1),
    ("uniform", 16),
    ("zipf", 16),
    ("one-expert", 20),
    ("ragged", 40),
    ("uniform", 64),
    ("zipf", 64),
    ("uniform", 256),
    ("balanced", 256),
    ("uniform", 1024),  # tiles split across many writers, several tiles per expert
    ("balanced", 1024),
]


@pytest.fixture(scope="module")
def dsv3_w():
    return inputs.make_weights("dsv3", "bf16", seed=0)


@pytest.fixture(scope="module", params=DSV3_BM)
def dsv3(request, dsv3_w):
    W = dsv3_w
    op = ZMoe(ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=request.param), W.Wg, W.Wu, W.W2)
    oph = ZMoe(ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=request.param, dump_h=True), W.Wg, W.Wu, W.W2, share=op)
    yield op, W, oph
    del op, oph
    torch.cuda.empty_cache()


@pytest.mark.parametrize("g", GS)
@pytest.mark.parametrize("routing,M", DSV3_CASES)
def test_dsv3(dsv3, routing, M, g):
    op, W, oph = dsv3
    reps = 4 if M >= 1024 and g < 64 else REPS  # 0.1 - 0.8 s per launch there
    soak(op, routed(W, routing, M, 0), routed(W, routing, M, 1), g, reps=min(reps, REPS), oph=oph)


@pytest.mark.parametrize("routing,M", [("uniform", 1), ("ragged", 40), ("uniform", 64), ("uniform", 1024), ("balanced", 1024)])
def test_dsv3_kernel_h(dsv3, routing, M):
    """The intermediate h itself (debug dump of the LDS block) against the exact fp64 h, and y of the dump build
    at several g against the formula evaluated with that h: no near-tie allowance needed anywhere."""
    op, W, oph = dsv3
    inp = routed(W, routing, M, 0)
    ref, worst = reference_from_kernel_h(oph, inp)
    hd0 = oph.hd.clone()
    for g in (7, 64, 256, 257, 1000):
        y = torch.full((M, W.H), float("nan"), dtype=torch.bfloat16, device=DEV)
        oph.hd.fill_(float("nan"))
        oph(inp.x, inp.topk_ids, inp.topk_w, g=g, y=y)
        nv = int(oph.num_valid[0].item())
        assert torch.equal(oph.hd[:nv].view(torch.int16), hd0[:nv].view(torch.int16)), f"h depends on g ({g})"
        m = inputs.compare(y, ref)
        assert not m["nan"] and m["n_bad"] == 0, (g, m)
        yn = op(inp.x, inp.topk_ids, inp.topk_w, g=g, direct=False)  # the dump build plans with the sorter: like for like
        assert torch.equal(yn.view(torch.int16), y.view(torch.int16)), f"dump build and normal build differ at g={g}"
        md = inputs.compare(op(inp.x, inp.topk_ids, inp.topk_w, g=g), ref)  # the default path (M <= 256: the kernel's own plan, equal-unit cut)
        assert not md["nan"] and md["n_bad"] == 0, (g, md)
    print(f"\n  M={M} {routing} BM={op.cfg.BM}: kernel h within {worst:.3f} bf16 ulp of exact; y in tolerance with it at 5 g; rel_rms={m['rel_rms']:.2e}")
