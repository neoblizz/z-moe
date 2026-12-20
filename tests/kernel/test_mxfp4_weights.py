"""Tests of MXFP4 weights (ZMoeConfig.w_dtype = "fp4"), of h chunks and of the builds for real row blocks.

The kernel reads the packed tensors that FlyDSL's moe_2stage_a16wmix takes and converts them to bf16 in the
sweeps.  The reference is the fp64 formula on the dequantized weights, which are exact in bf16, so the tolerance is
the one of test_bf16_basics.py with no element outside.  Every configuration runs 20 launches back to back,
alternating two inputs, into NaN-filled outputs.  It runs at most 4 launches in the timestamp build and, at
g < 64, in the DeepSeek-V3 cases with M >= 1024 and in those of test_dsv3_big_tiles.  The first output of each
input is compared with the reference, all repeats must be equal bit for bit, and the status word must be 0
(test_any_grid.soak).
ZMOE_REPS sets the repeats, and ZMOE_W4_BM="16,32,64,128" sets the tile heights of the DeepSeek-V3 cases.

    python -m pytest tests/kernel/test_mxfp4_weights.py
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
from test_any_grid import DSV3_CASES, GS, REPS, SMALL_CASES, reference_from_kernel_h, routed, soak

pytestmark = pytest.mark.gpu

DEV = "cuda"
inputs.SHAPES.setdefault("w4_small", (8, 2, 256, 512))  # E, K, H, I: 8 units per tile, h fits the LDS at BM 64
inputs.SHAPES.setdefault("w4_chunk", (8, 2, 256, 2048))  # 32 units per tile: BM 64 holds h in chunks of 14 units


def make_op(W, BM, **kw):
    cfg = ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=BM, w_dtype="fp4" if W.w_dtype == "mxfp4" else "bf16", **kw)
    if cfg.fp4:
        return ZMoe(cfg, packed=inputs.preshuffle_mxfp4(W))
    return ZMoe(cfg, W.Wg, W.Wu, W.W2)


# ------------------------------------------------------------------------------------------- small shapes
@pytest.fixture(scope="module")
def small_w():
    return inputs.make_weights("w4_small", "mxfp4", seed=1)


@pytest.fixture(scope="module", params=[16, 32, 64, 128, 256])
def small(request, small_w):
    return make_op(small_w, request.param), small_w


@pytest.mark.parametrize("g", GS)
@pytest.mark.parametrize("routing,M", SMALL_CASES)
def test_small(small, routing, M, g):
    op, W = small
    soak(op, routed(W, routing, M, 1), routed(W, routing, M, 2), g)


@pytest.fixture(scope="module", params=["mxfp4", "bf16"])
def chunk(request):
    W = inputs.make_weights("w4_chunk", request.param, seed=3)
    op = make_op(W, 64)
    assert op.cfg.U == 32
    return op, W


@pytest.mark.parametrize("g", GS)
@pytest.mark.parametrize("routing,M", [("uniform", 33), ("zipf", 40), ("one-expert", 50), ("uniform", 1), ("ragged", 41), ("uniform", 700)])
def test_chunked_h(chunk, routing, M, g):
    op, W = chunk
    soak(op, routed(W, routing, M, 1), routed(W, routing, M, 2), g)


def test_small_ktime(small_w):
    """Timestamp build with fp4 weights: same results, one valid record per workgroup, ordered stamps."""
    W = small_w
    op = make_op(W, 32, ktime=True)
    A, B = routed(W, "uniform", 700, 1), routed(W, "zipf", 700, 2)
    for g in (1, 7, 256, 257, 1000):
        soak(op, A, B, g, reps=4)
        d = op.kt.decode()
        n = d["ns"][:g]
        assert d["valid"][:g].all() and (d["wg"][:g] == torch.arange(g).numpy()).all()
        assert (n[:, ktime.T_WORK_END] >= n[:, ktime.T_START]).all() and (n[:, ktime.T_RED_END] >= n[:, ktime.T_WORK_END]).all()


@pytest.mark.parametrize("shape,bms", [((256, 512), (16, 32, 64, 128, 256)), ((256, 2048), (64, 128))])
@pytest.mark.parametrize("wd", ["fp4", "bf16"])
def test_integer_exact_any_g(shape, bms, wd):
    """Integer data (exactly representable in MXFP4), h = gate * up: every partial and every sum is exact, so all
    grid sizes, both weight datatypes, every chunking and every row-block count must give the reference's bits."""
    (H, I), E, K = shape, 8, 2  # noqa: E741
    gen = torch.Generator().manual_seed(11)
    bf = torch.bfloat16
    sparse = lambda *s: (torch.randint(-1, 2, s, generator=gen) * (torch.rand(*s, generator=gen) < 8 / H)).float()  # noqa: E731
    W1 = torch.cat([sparse(E, I, H), sparse(E, I, H)], dim=1).to(DEV)  # [E, 2I, H]: gate rows, then up rows
    W2 = (torch.randint(-1, 2, (E, H, I), generator=gen) * (torch.rand(E, H, I, generator=gen) < 0.25)).float().to(DEV)
    q1, s1 = inputs.mxfp4_quant(W1.view(E * 2 * I, H))
    q2, s2 = inputs.mxfp4_quant(W2.view(E * H, I))
    assert torch.equal(inputs.mxfp4_dequant(q1, s1).view_as(W1), W1) and torch.equal(inputs.mxfp4_dequant(q2, s2).view_as(W2), W2)
    W = inputs.Weights("int", E, K, H, I, "mxfp4" if wd == "fp4" else "bf16", False, 0, W1.to(bf), W2.to(bf), q1, s1, q2, s2)
    for BM in bms:
        if BM > 64 and wd != "fp4":
            continue  # tiles of 128 / 256 rows: MXFP4 weights only
        op = make_op(W, BM, act="mul")
        for M in (1, 37, 300) + ((600, 1100) if BM > 64 else ()):  # 150 / 275 rows per expert: up to 16 real row blocks
            x = torch.randint(-1, 2, (M, H), generator=gen).to(bf).to(DEV)
            ids = torch.stack([torch.randperm(E, generator=gen)[:K] for _ in range(M)]).to(torch.int32).to(DEV)
            tw = torch.tensor([0.5, 1.0, 2.0])[torch.randint(0, 3, (M, K), generator=gen)].to(DEV)
            ref = torch.zeros(M, H, dtype=torch.float64, device=DEV)
            for t in range(M):
                for s in range(K):
                    e = int(ids[t, s])
                    h = (W.Wg[e].double() @ x[t].double()) * (W.Wu[e].double() @ x[t].double())
                    assert h.abs().max() < 256
                    ref[t] += float(tw[t, s]) * (W.W2[e].double() @ h)
            assert 0 < ref.abs().max() < 2**24
            ref = ref.float().to(bf)
            for g in GS:
                y = torch.full((M, H), float("nan"), dtype=bf, device=DEV)
                op(x, ids, tw, g=g, y=y)
                torch.cuda.synchronize()
                assert op.status() == 0
                assert torch.equal(y.float(), ref.float()), (wd, BM, M, g, (y.float() - ref.float()).abs().max())


# ------------------------------------------------------------------------------------------- no atomics
@pytest.mark.parametrize("bm", [32, 64, 128])
def test_no_atomics_in_isa(tmp_path, bm):
    """LLVM IR and final ISA of the DeepSeek-V3 a16w4 kernel (with and without timestamps): no atomic anywhere,
    and it is the real kernel (MFMA, the fp4 upconvert, device-scope stores)."""
    here = os.path.dirname(os.path.abspath(__file__))
    pat = re.compile(r"atomic|cmpxchg|cmpswap|atomicrmw", re.I)
    for kt in (0, 1):
        d = tmp_path / f"bm{bm}_kt{kt}"
        env = dict(os.environ, FLYDSL_DUMP_IR="1", FLYDSL_DUMP_DIR=str(d), FLYDSL_RUNTIME_ENABLE_CACHE="0")
        subprocess.run(
            [sys.executable, os.path.join(here, "support", "isa_dump.py"), str(bm), str(kt), "fp4"],
            env=env, check=True, capture_output=True, timeout=900,
        )  # fmt: skip
        isa = [f for k in ("zmoe", "zmoe_plan", "zmoe_plan1") for f in glob.glob(str(d / k / "*final_isa*"))]  # (zmoe_plan1: the one-launch plan, default-on)
        ll = [f for k in ("zmoe", "zmoe_plan", "zmoe_plan1") for f in glob.glob(str(d / k / "*llvm_ir*"))]
        assert len(isa) == 3 and len(ll) >= 3, (isa, ll)
        for f in isa + ll:
            hits = [ln for ln in open(f).read().splitlines() if pat.search(ln)]
            assert not hits, (f, hits[:5])
        body = open([f for f in isa if "/zmoe/" in f][0]).read()
        assert "v_mfma" in body and "sc1" in body and "v_cvt_scalef32_pk_bf16_fp4" in body
        res = {k: int(re.search(r"\." + k + r":\s+(\d+)", body).group(1)) for k in ("vgpr_spill_count", "private_segment_fixed_size")}
        # Register spills and scratch of the DEFAULT build, pinned: none in the builds without stamps, as in the tag's (the
        # MXFP4 build of tile height 64 takes its accumulators' zero from one register: ZMoeConfig.zreg / ZR;
        # without that it has 4 VGPR spills / 20 B, stamped 8 / 36 B).  The stamped (ktime, debug) build of height 128 still has 1 / 8 B.
        # Any change of these numbers must be looked at.
        want = {(128, 1): (1, 8)}.get((bm, kt), (0, 0))
        assert res == {"vgpr_spill_count": want[0], "private_segment_fixed_size": want[1]}, (bm, kt, res)


# ------------------------------------------------------------------------------------------- DeepSeek-V3
W4_BM = [int(b) for b in os.environ.get("ZMOE_W4_BM", "16,32,64,128").split(",")]
BIG_CASES = [  # tiles with up to 8 (BM 128) real 16-row blocks, full and ragged
    ("one-expert", 200),  # K experts with 200 rows each: tiles of 128 + 72 rows at BM 128
    ("zipf", 1024),
    ("uniform", 4096),  # about 128 rows per expert, every fill
    ("balanced", 4096),  # exactly 128 rows per expert
]


@pytest.fixture(scope="module")
def dsv3_w():
    return inputs.make_weights("dsv3", "mxfp4", seed=0)


@pytest.fixture(scope="module", params=W4_BM)
def dsv3(request, dsv3_w):
    W = dsv3_w
    op = make_op(W, request.param)
    oph = ZMoe(ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=request.param, w_dtype="fp4", dump_h=True), share=op)
    yield op, W, oph
    del op, oph
    torch.cuda.empty_cache()


@pytest.mark.parametrize("g", GS)
@pytest.mark.parametrize("routing,M", DSV3_CASES)
def test_dsv3(dsv3, routing, M, g):
    op, W, oph = dsv3
    reps = 4 if M >= 1024 and g < 64 else REPS
    soak(op, routed(W, routing, M, 0), routed(W, routing, M, 1), g, reps=min(reps, REPS), oph=oph)


@pytest.mark.parametrize("g", GS)
@pytest.mark.parametrize("routing,M", BIG_CASES)
def test_dsv3_big_tiles(dsv3, routing, M, g):
    op, W, oph = dsv3
    if op.cfg.BM < 64:
        pytest.skip("covered at BM 64 and 128")
    reps = 4 if g < 64 else REPS
    soak(op, routed(W, routing, M, 0), routed(W, routing, M, 1), g, reps=min(reps, REPS), oph=oph)


@pytest.mark.parametrize("routing,M", [("uniform", 1), ("ragged", 40), ("uniform", 64), ("uniform", 1024), ("balanced", 1024), ("balanced", 4096)])
def test_dsv3_kernel_h(dsv3, routing, M):
    """The kernel's own h (debug dump of the LDS chunks) against the exact fp64 h on the dequantized weights, and
    y against the formula evaluated with that h: no near-tie allowance; dump build and normal build bit-equal."""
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


# ------------------------------------------------------------------------------------------- E = 257, k = 9
@pytest.fixture(scope="module")
def shared_w():
    return inputs.make_weights("dsv3", "mxfp4", shared=True, seed=0)


@pytest.fixture(scope="module", params=[b for b in W4_BM if b >= 32])
def shared(request, shared_w):
    W = shared_w
    op = make_op(W, request.param)
    oph = ZMoe(ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=request.param, w_dtype="fp4", dump_h=True), share=op)
    yield op, W, oph
    del op, oph
    torch.cuda.empty_cache()


@pytest.mark.parametrize("g", GS)
@pytest.mark.parametrize("routing,M", [("uniform", 1), ("zipf", 64), ("uniform", 256), ("uniform", 1024), ("balanced", 1024)])
def test_dsv3_shared_expert(shared, routing, M, g):
    """Folded shared expert: expert 256 is routed by every token in slot 8 with weight 1 (M rows on one expert)."""
    op, W, oph = shared
    assert (W.E, W.K) == (257, 9)
    reps = 4 if M >= 1024 and g < 64 else REPS
    soak(op, routed(W, routing, M, 0), routed(W, routing, M, 1), g, reps=min(reps, REPS), oph=oph)  # routed(): cached inputs
