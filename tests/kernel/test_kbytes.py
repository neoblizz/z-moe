"""ZMoeConfig.kbytes (off by default): the K steps of narrow gate / up passes sized by bytes.

A one-unit pass is the K-split pass in every call; in a two-unit pass two wavefronts take the two halves of K.
The last bits of h depend on the width of the pass that computes a neuron, so every result is checked against
the fp64 reference with the tie check of test_any_grid.verify.

    python -m pytest tests/kernel/test_kbytes.py
"""

import pytest
import torch

from support import inputs
from zmoe.kernel import zmoe as Z
from test_decode_plans import both, nan_y
from test_argument_gaps_and_duplicates import close
from test_any_grid import GS, routed, soak, verify
from test_mxfp4_weights import make_op

pytestmark = pytest.mark.gpu

inputs.SHAPES.setdefault("ks_1024", (8, 2, 1024, 256))  # E, K, H, I: 4 units per tile
inputs.SHAPES.setdefault("ks_1536", (16, 4, 1536, 384))  # 6 units per tile
inputs.SHAPES.setdefault("ks_2560", (8, 2, 2560, 128))  # 2 units per tile


def test_where_it_applies():
    base = dict(H=7168, I=2048, E=256, K=8, w_dtype="fp4")
    assert not Z.ZMoeConfig(**base).kbytes and not Z.ZMoeConfig(**base).KB
    for bm, on in ((16, True), (32, True), (64, False), (128, False)):
        c = Z.ZMoeConfig(**base, BM=bm, kbytes=True)
        assert c.KB == on and c.GAP == on, bm  # where it does not apply the build is the default one (no gaps)
    assert not Z.ZMoeConfig(**dict(base, w_dtype="bf16"), kbytes=True).KB
    assert not Z.ZMoeConfig(**dict(base, H=7168 + 256), kbytes=True).KB  # whole 128-wide K steps per quarter
    assert Z.ZMoeConfig(**dict(base, I=256), kbytes=True).KB and Z.ZMoeConfig(**base, kbytes=True, ksplit_on=True).KB


@pytest.fixture(scope="module", params=["ks_1024", "ks_1536", "ks_2560"])
def kb(request):
    W = inputs.make_weights(request.param, "mxfp4", seed=1)
    op = make_op(W, 16, kbytes=True)
    assert op.cfg.KB and op.cfg.g_slots(1) == (8, 4, 2, 1)
    return op, W


@pytest.mark.parametrize("g", GS)
@pytest.mark.parametrize("routing,M", [("uniform", 1), ("uniform", 2), ("uniform", 5), ("zipf", 16), ("one-expert", 7), ("uniform", 40), ("one-expert", 100), ("uniform", 200)])
def test_kbytes(kb, routing, M, g):
    op, W = kb
    for seed in (1, 2):
        both(op, routed(W, routing, M, seed), g)
    assert op.fallbacks == 0


@pytest.mark.parametrize("g", [1, 7, 64, 256, 257, 1000])
def test_kbytes_sorter_plan(kb, g):
    op, W = kb
    inp = routed(W, "uniform", 600, 1)
    verify(op, inp, op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(600, W.H)))
    assert op.status() == 0


@pytest.mark.parametrize("name", ["ks_1024", "ks_1536"])
@pytest.mark.parametrize("routing,M,g", [("uniform", 1, None), ("uniform", 1, 2), ("uniform", 5, 3), ("zipf", 16, 7), ("uniform", 40, 64), ("uniform", 40, None)])
def test_kbytes_height_32(name, routing, M, g):
    W = inputs.make_weights(name, "mxfp4", seed=1)
    op = make_op(W, 32, kbytes=True)
    assert op.cfg.KB
    inp = routed(W, routing, M, 1)
    verify(op, inp, op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H)))
    assert op.status() == 0


def test_kbytes_repeatable_and_close_to_the_default_build(kb):
    """The same call twice: the same bits.  The default build: every element within the reference tolerance of this one
    (the K sums of narrow passes are taken in another order)."""
    op, W = kb
    op0 = make_op(W, 16)
    for routing, M, g in (("uniform", 1, 256), ("uniform", 2, None), ("zipf", 16, 7), ("uniform", 40, None), ("uniform", 200, 64)):
        inp = routed(W, routing, M, 1)
        y1 = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H))
        y2 = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H))
        y0 = op0(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H))
        assert op.status() == 0 and op0.status() == 0 and torch.equal(y1.view(torch.int16), y2.view(torch.int16))
        m = inputs.compare(y1, y0.double())
        assert not m["nan"] and m["n_bad"] == 0 and m["rel_rms"] < 2e-3, (routing, M, g, m)


def test_kbytes_mask_and_soak(kb):
    op, W = kb
    mask = torch.zeros(W.E, dtype=torch.int32, device="cuda")
    mask[: W.E // 2] = 1
    inp = routed(W, "uniform", 40, 2)
    y = op(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(40, W.H), expert_mask=mask)
    ref = inputs.reference(inp.x, inp.topk_ids, inp.topk_w * (mask[inp.topk_ids.long()] != 0).float(), W.W1, W.W2)
    assert op.status() == 0
    close(inp, y, ref, mask)  # inside the tolerance, or rounding ties of h (the direct tie check)
    soak(op, routed(W, "uniform", 5, 1), routed(W, "zipf", 16, 2), None)
    soak(op, routed(W, "uniform", 1, 1), routed(W, "uniform", 2, 2), 256)
    assert op.status() == 0 and op.retries == 0


# ---- kbytes="gate": the split only where a rank holds at most two units
GATE_CALLS = [("uniform", 1, None), ("uniform", 1, 256), ("uniform", 2, None), ("uniform", 2, 3), ("uniform", 5, None), ("uniform", 5, 2), ("zipf", 16, 7),
              ("zipf", 16, None), ("one-expert", 7, None), ("one-expert", 7, 1), ("uniform", 40, None), ("uniform", 40, 7), ("uniform", 200, None), ("uniform", 200, 16),
              ("uniform", 5, 256), ("zipf", 16, 256), ("uniform", 40, 256), ("uniform", 200, 256)]  # a grid of 256: one unit per rank while the units are at most 256


def test_kb_gate_where_it_applies():
    base = dict(H=7168, I=2048, E=256, K=8, w_dtype="fp4")
    c = Z.ZMoeConfig(**base, BM=16, kbytes="gate")
    assert c.KB and c.KBG and c.GAP and c.KB is True
    k = Z.ZMoeConfig(**base, BM=16, kbytes=True)
    assert k.KB and not k.KBG and not Z.ZMoeConfig(**base, BM=16).KBG
    for bm in (64, 128):  # where kbytes does not apply the build is the default one
        assert not Z.ZMoeConfig(**base, BM=bm, kbytes="gate").KB and not Z.ZMoeConfig(**base, BM=bm, kbytes="gate").KBG
    assert Z.kb_gate(256, 256) and Z.kb_gate(512, 256) and not Z.kb_gate(513, 256) and Z.kb_gate(2, 1) and not Z.kb_gate(3, 1)
    c1 = Z.ZMoeConfig(**base, BM=16, kbytes="gate1")
    assert c1.KB and c1.KBG and c1.GAP and c1.KBN == 1 and c.KBN == 2
    assert Z.kb_gate(256, 256, 1) and not Z.kb_gate(257, 256, 1) and Z.kb_gate(1, 1, 1) and not Z.kb_gate(2, 1, 1)
    for tiles, on in ((1, True), (8, True), (9, False), (12, False), (16, False), (17, False), (128, False)):  # "gate1": M 1 only
        assert Z.kb_gate(tiles * 32, Z.grid_rule(tiles, 32, 256), 1) == on, tiles
    # DeepSeek-V3 (32 units per tile) on 256 CUs under the grid rule: up to 16 tiles (M 1, M 2) take the split, 17 and more do not
    for tiles, on in ((1, True), (8, True), (9, True), (12, True), (16, True), (17, False), (32, False), (100, False), (128, False), (146, False), (256, False)):
        assert Z.kb_gate(tiles * 32, Z.grid_rule(tiles, 32, 256)) == on, tiles


@pytest.fixture(scope="module", params=[(s, v) for s in ("ks_1024", "ks_1536", "ks_2560") for v in ("gate", "gate1")], ids=lambda p: f"{p[0]}-{p[1]}")
def kbg(request):
    W = inputs.make_weights(request.param[0], "mxfp4", seed=1)
    ops = make_op(W, 16, kbytes=request.param[1]), make_op(W, 16, kbytes=True), make_op(W, 16)
    assert ops[0].cfg.KBG and ops[1].cfg.KB and not ops[1].cfg.KBG and not ops[2].cfg.KB
    return ops, W


def test_kb_gate_bits(kbg):
    """A call the gate takes (host mirror: Z.kb_gate on the direct plan's units and working ranks): the bits of the
    kbytes=True build.  Every other call: the bits of the default build.  Both kinds occur, and the split moves bits."""
    (opg, opk, op0), W = kbg
    c = opg.cfg
    fired = moved = plain = 0
    for routing, M, g in GATE_CALLS:
        for seed in (1, 2):
            inp = routed(W, routing, M, seed)
            both(opg, inp, g)  # against the fp64 reference; the sorter plan with the same pieces gives the same bits
            yg, yk, y0 = (op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H), direct=True) for op in (opg, opk, op0))
            rows = torch.bincount(inp.topk_ids.flatten().long(), minlength=W.E)
            tiles = int(((rows + c.BM - 1) // c.BM).sum().item())
            ge = Z.grid_rule(tiles, c.U, c.CUS, c.CUS, c.SEAM) if g is None else max(1, min(g, tiles * c.U))
            on = Z.kb_gate(tiles * c.U, ge, c.KBN)
            same = lambda a, b: torch.equal(a.view(torch.int16), b.view(torch.int16))  # noqa: E731
            assert same(yg, yk if on else y0), (routing, M, g, seed, tiles, ge, on)
            fired, plain, moved = fired + on, plain + (not on), moved + (on and not same(yk, y0))
    assert moved > 0 and plain > 0 and opg.fallbacks == 0 and opg.retries == 0, (fired, moved, plain)
