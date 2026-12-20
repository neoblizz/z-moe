"""The layout of the fp32 partial outputs (ZMoeConfig.slab_blk).

slab_blk = True lays the slab out in row records of 128 B and lets the two stores of a pair of column blocks
carry rows 0 to 7 and rows 8 to 15 of both blocks.  The bits of y do not change.  One test runs only with
ZMOE_ISA_GUARD=1.

    python -m pytest tests/kernel/test_slab_layout.py
"""

import os

import pytest
import torch

from support import inputs
from zmoe.kernel.op import ZMoeOp
from zmoe.kernel.zmoe import ZMoe, ZMoeConfig

pytestmark = pytest.mark.gpu

DEV = "cuda"
NAN = float("nan")
S = dict(H=7168, I=2048, E=256, K=8)
SHADOW = ("st", "rd", "sc")
PTS = [(64, "uniform", 255, 16), (16, "zipf", 7, 16), (1, "uniform", 256, 16), (128, "replay:decode", 257, 16), (300, "uniform", 257, 32),
       (40, "uniform", 2, 32), (1024, "uniform", 256, 64), (256, "zipf", 7, 64), (4096, "balanced", 256, 128), (2048, "replay:prefill", 257, 128)]


@pytest.fixture(scope="module")
def dsv3_w():
    W = inputs.make_weights("dsv3", "mxfp4", seed=0)
    return W, inputs.preshuffle_mxfp4(W)


def mk(W, pk, **kw):
    return ZMoeOp(H=W.H, I=W.I, E=W.E, K=W.K, w_dtype="fp4", packed=pk, **kw)


def run(op, inp, g, bm=None):
    y = torch.full((inp.M, inp.H), NAN, dtype=torch.bfloat16, device=DEV)
    op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=y, bm=bm)
    torch.cuda.synchronize()
    return y


def same(a, b):
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


def test_config():
    import dataclasses

    assert {f.name: f.default for f in dataclasses.fields(ZMoeConfig)}["slab_blk"] is None  # None = True: on by default
    assert ZMoeConfig(BM=128, w_dtype="fp4", **S).SBF == ("sl32", "pr")
    c = ZMoeConfig(BM=128, w_dtype="fp4", slab_blk=(), **S)
    assert c.SBF == () and c.slab_rq == 0 and ZMoeConfig(BM=128, w_dtype="fp4", slab_blk=False, **S).SBF == ()
    t = ZMoeConfig(BM=128, w_dtype="fp4", slab_blk=True, **S)
    assert t.SBF == ("sl32", "pr") and t.slab_rq == 8 and t.slab_bytes == c.slab_bytes and t.h_bytes == c.h_bytes
    assert ZMoeConfig(BM=16, slab_blk=("sl",), **S).slab_rq == 4 and ZMoeConfig(BM=16, slab_blk=("sl64", "hk"), **S).slab_rq == 16
    for bad in (("pr",), ("sl", "pr"), ("sl", "sl32"), ("b2",)):
        with pytest.raises(AssertionError):
            ZMoeConfig(BM=128, w_dtype="fp4", slab_blk=bad, **S)


# ------------------------------------------------------------------------------------------------ the address algebra
def _store_bytes(H, nm, n, cbr, paired, half=False):
    """Host mirror of the D epilogue (kernel/zmoe.py: blk_lane, blk_piece, the paired stores): every store of one slab
    -> [(bytes of its 64 lanes' first byte, [(row, piece, unit) of each lane])].  A piece = 64 B of a row (fp32: a
    16-column block; pair-packed: a pair of them); cbr = pieces per row record (0: the row-major slab)."""
    srow = H * (2 if half else 4)
    npc = srow // 64  # pieces of a row
    per = n // 2 if half else n  # pieces a wavefront stores per pass
    out = []
    for p in range(npc // (4 * per)):
        for v in range(4):
            base = p * 4 + v
            for mi in range(nm):
                if paired:
                    for i in range(per // 2):
                        soff = (base * (per // 2) + i) * 2048 + mi * 16 * srow
                        for hi in (0, 1):  # lo: rows 0 .. 7 of both pieces; hi: rows 8 .. 15
                            lanes = [(soff + 1024 * hi + (r16 & 7) * 128 + (r16 >> 3) * 64 + q4 * 16,
                                      (mi * 16 + ((r16 & 7) + 8 * hi), base * per + 2 * i + (r16 >> 3), q4)) for q4 in range(4) for r16 in range(16)]
                            out.append(lanes)
                    continue
                for nb in range(per):
                    c = base * per + nb
                    if cbr:
                        soff, lane = (c // cbr) * cbr * 1024 + (c % cbr) * 64 + mi * 16 * srow, lambda r16, q4: r16 * cbr * 64 + q4 * 16
                    else:
                        soff, lane = c * 64 + mi * 16 * srow, lambda r16, q4: r16 * srow + q4 * 16
                    out.append([(soff + lane(r16, q4), (mi * 16 + r16, c, q4)) for q4 in range(4) for r16 in range(16)])
    return out


def _load_byte(H, cbr, row, unit, half=False):
    """Host mirror of the reducer (blk_row, blk_unit; slab_row / slab_slot): 16 B unit `unit` of `row` -> byte in the slab."""
    srow = H * (2 if half else 4)
    if not cbr:
        return row * srow + unit * 16
    rq = 4 * cbr
    return (row >> 4) * 16 * srow + (row & 15) * cbr * 64 + (unit // rq) * cbr * 1024 + (unit % rq) * 16


@pytest.mark.parametrize("H,bm,n", [(7168, 128, 8), (7168, 64, 14), (7168, 16, 16), (256, 32, 2), (512, 64, 4)])
@pytest.mark.parametrize("cbr,paired", [(0, False), (1, False), (2, False), (4, False), (2, True)])
@pytest.mark.parametrize("half", [False, True])
def test_layout_host(H, bm, n, cbr, paired, half):
    per = n // 2 if half else n
    if (H * (2 if half else 4)) % max(cbr * 64, 64) or (half and n % 2) or (paired and per % 2):
        pytest.skip("this shape does not take the layout (ZMoeConfig asserts it; the pairing needs an even number of pieces)")
    srow, nm = H * (2 if half else 4), bm // 16
    seen = {}
    for st in _store_bytes(H, nm, n, cbr, paired, half):
        addr = sorted(a for a, _ in st)
        if cbr == 1 or paired:  # one contiguous KiB of whole 128 B lines
            assert addr == list(range(addr[0], addr[0] + 1024, 16)) and addr[0] % 128 == 0, (cbr, paired, addr[:4])
        for a, (row, piece, q4) in st:
            assert a not in seen and 0 <= a < bm * srow
            seen[a] = (row, piece, q4)
            assert _load_byte(H, cbr, row, piece * 4 + q4, half) == a, (row, piece, q4)  # the reducer reads it there
    assert len(seen) == bm * srow // 16  # every 16 B of the slab, once
    if cbr >= 2:  # a reducer load of 64 lanes (64 consecutive units of a row): whole 128 B lines
        for row in (0, 7, 8, bm - 1):
            for u0 in range(0, srow // 16, 64):
                lines = {}
                for u in range(u0, min(u0 + 64, srow // 16)):
                    lines.setdefault(_load_byte(H, cbr, row, u, half) // 128, []).append(u)
                assert all(len(x) == 8 for x in lines.values()), (row, u0)


# ------------------------------------------------------------------------------------------------ on the GPU
@pytest.mark.parametrize("shadow", [(), SHADOW])
def test_bits_true(dsv3_w, shadow):
    """slab_blk=True (128 B row records, paired stores) against the default op: bit-equal at every point; the default
    is checked against PyTorch."""
    W, pk = dsv3_w
    ref, new = mk(W, pk, shadow=(), slab_blk=()), mk(W, pk, shadow=shadow, slab_blk=True)
    for ci, (M, routing, g, bm) in enumerate(PTS):
        for s in range(2):
            inp = inputs.make_inputs(M, routing, W, 111 + 2 * ci + s)
            y0 = run(ref, inp, g, bm)
            if s == 0:
                m = inputs.compare(y0, inp.reference())
                inp._ref.clear()
                assert not m["nan"] and m["n_bad"] <= 256, (M, routing, m)
            assert same(run(new, inp, g, bm), y0), (shadow, M, routing, g, bm)
            assert same(run(new, inp, None, bm), run(ref, inp, None, bm)), (shadow, M, routing, bm)
    assert new.retries == 0 and ref.retries == 0 and new.fallbacks == ref.fallbacks


@pytest.mark.parametrize("feat", [("sl",), ("sl32",), ("sl64",), ("hk",), ("sl32", "pr", "hk")])
def test_bits_features(dsv3_w, feat):
    """The other layouts of the experiment (refuted or without effect on the call time, kept as ablations):
    bit-equal to the default at tile height 128, whole tiles and K-seam pieces."""
    W, pk = dsv3_w
    ref, new = mk(W, pk, shadow=(), slab_blk=()), mk(W, pk, shadow=SHADOW, slab_blk=feat)
    for ci, (M, routing, g) in enumerate([(4096, "balanced", 256), (2048, "replay:prefill", 257), (300, "uniform", 64)]):
        inp = inputs.make_inputs(M, routing, W, 131 + ci)
        assert same(run(new, inp, g, 128), run(ref, inp, g, 128)), (feat, M, routing, g)
    assert new.retries == 0 and new.fallbacks == 0


@pytest.mark.parametrize("feat", [True, ("sl",)])
def test_bits_q15(dsv3_w, feat):
    """The pair-packed half-size slab (slab_q15) in a block layout: the same bits as slab_q15 on the row-major slab
    (True: the stores of two adjacent slots carry whole 128 B row records, as the fp32 stores of a pair of blocks do)."""
    W, pk = dsv3_w
    ref, new = mk(W, pk, shadow=SHADOW, slab_q15=True, slab_blk=()), mk(W, pk, shadow=SHADOW, slab_q15=True, slab_blk=feat)
    for ci, (M, routing, g) in enumerate([(4096, "balanced", 256), (2048, "replay:prefill", 257)]):
        inp = inputs.make_inputs(M, routing, W, 141 + ci)
        assert ref.packs(M) and same(run(new, inp, g, 128), run(ref, inp, g, 128)), (feat, M, routing, g)
    assert new.wide_fallbacks == ref.wide_fallbacks == 0


@pytest.mark.skipif(os.environ.get("ZMOE_ISA_GUARD") != "1", reason="launches builds that were not checked by hand: run with ZMOE_ISA_GUARD=1")
@pytest.mark.parametrize("bm", [16, 32, 64])
def test_bits_bf16_small(bm):
    """bf16 weights (the suites' small shape): slab_blk=True is bit-equal to the default at every grid size."""
    inputs.SHAPES.setdefault("m2_small", (8, 2, 256, 512))
    W = inputs.make_weights("m2_small", "bf16", seed=1)
    kw = dict(H=W.H, I=W.I, E=W.E, K=W.K, BM=bm)
    ref, new = ZMoe(ZMoeConfig(slab_blk=(), **kw), W.Wg, W.Wu, W.W2), ZMoe(ZMoeConfig(slab_blk=True, **kw), W.Wg, W.Wu, W.W2)
    for ci, (M, routing) in enumerate([(41, "uniform"), (200, "uniform"), (700, "zipf"), (1, "uniform")]):
        inp = inputs.make_inputs(M, routing, W, 151 + ci)
        for g in (256, 3, 257, 1):
            ys = []
            for op in (ref, new):
                y = torch.full((M, W.H), NAN, dtype=torch.bfloat16, device=DEV)
                op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=y)
                torch.cuda.synchronize()
                assert op.status() == 0
                ys.append(y)
            assert same(ys[0], ys[1]), (bm, M, routing, g)
