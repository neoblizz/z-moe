"""ZMoeConfig.nla: the remainder sweeps of 1, 2 and 4 units of one-block tiles load further ahead.

The same loads in the same K order and the same sums: the output has the bits of the build without it.  The tests
check where the flag applies, the bits, and that the calls reach every narrow pass.

    python -m pytest tests/kernel/test_narrow_pass_lookahead.py
"""

import dataclasses


import pytest
import torch

from support import inputs
from zmoe.kernel import zmoe as Z
from test_decode_plans import both, nan_y
from test_any_grid import routed, verify
from test_mxfp4_weights import make_op

pytestmark = pytest.mark.gpu

inputs.SHAPES.setdefault("nla_12", (64, 4, 1024, 768))  # E, K, H, I: 12 units per tile (8 + 4 at g = 1)
inputs.SHAPES.setdefault("nla_2", (256, 8, 512, 128))  # 2 units per tile
inputs.SHAPES.setdefault("pc_small", (160, 4, 512, 1024))  # 16 units per tile
inputs.SHAPES.setdefault("nla_g", (64, 2, 512, 128))  # 2 units per tile, 4 units at M 1: a grid of 7 has one-unit ranks


def test_nla_where_it_applies():
    base = dict(H=7168, I=2048, E=256, K=8, w_dtype="fp4")
    c0 = Z.ZMoeConfig(**base, BM=16, nla=False)
    assert not c0.nla and [c0.nla_la(n, 1) for n in (1, 2, 4, 8)] == [0, 0, 0, 0]
    c = Z.ZMoeConfig(**base, BM=16, nla=True)
    assert c.g_slots(1) == (8, 4, 2, 1) and [c.nla_la(n, 1) for n in (1, 2, 4, 8)] == [6, 4, 3, 0]
    assert c.lds_bytes == c0.lds_bytes and c.GAP == c0.GAP
    for bm in (16, 32, 64, 128):
        for nla in (True, (8, 8, 8), (16, 16, 16), (2, 4, 1)):
            cb = Z.ZMoeConfig(**base, BM=bm, nla=nla)
            for nme in range(1, cb.nm + 1):
                for n in (1, 2, 4, 6, 8):
                    d = cb.nla_la(n, nme)
                    assert d == 0 or (nme == 1 and n in cb.g_slots(1)[1:] and d >= 3), (bm, nla, nme, n, d)
                    if d:
                        assert d * (cb.lay(1)[0] + 4 * cb._slot(2 * n)) <= cb.lds_bytes and (d - 1) * (2 * n + 2) + n <= 63
    assert Z.ZMoeConfig(**base, BM=16, nla=(2, 4, 1)).nla_la(1, 1) == 0 and Z.ZMoeConfig(**base, BM=16, nla=(2, 4, 1)).nla_la(2, 1) == 4
    assert not Z.ZMoeConfig(**dict(base, w_dtype="bf16"), BM=16, nla=True).nla_la(1, 1)


def widths(op, g):
    """Remainder pass widths of the pieces of the last sorter plan at grid g (the chain of make_phases, MXFP4 8 / 4 / 2 / 1)."""
    out = set()
    for _, pcs in op.schedule(g):
        for _, a, b in pcs:
            rem = (b - a) % 8
            out.add(0 if rem == 0 else 8 if rem > 4 else 4 if rem > 2 else rem)
    return out


@pytest.fixture(scope="module", params=["nla_12", "nla_2", "pc_small"])
def ops(request):
    W = inputs.make_weights(request.param, "mxfp4", seed=1)
    op, op0 = make_op(W, 16, nla=True), make_op(W, 16, nla=False)
    assert op.cfg.g_slots(1) == (8, 4, 2, 1) and [op.cfg.nla_la(n, 1) for n in (1, 2, 4)] == [6, 4, 3]
    return request.param, op, op0, W


SEEN = {}


@pytest.mark.parametrize("g", [1, 7, 255, 256, 257, None])
@pytest.mark.parametrize("routing,M", [("uniform", 40), ("zipf", 16), ("uniform", 5)])
def test_nla_bits_of_the_default_build(ops, routing, M, g):
    name, op, op0, W = ops
    for seed in (1, 2):
        inp = routed(W, routing, M, seed)
        both(op, inp, g)  # the fp64 reference; direct plan = sorter plan where they cut alike
        SEEN.setdefault(name, set()).update(widths(op, g))
        for direct in (True, False):
            y1 = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H), direct=direct)
            y0 = op0(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H), direct=direct)
            assert op.status() == 0 and op0.status() == 0
            assert torch.equal(y1.view(torch.int16), y0.view(torch.int16)), (name, routing, M, g, seed, direct)
    assert op.fallbacks == 0 and op.retries == 0


def test_nla_calls_hold_every_narrow_pass(ops):
    """(after the test above: module order) the calls swept remainder passes of 1, 2 and 4 units."""
    name, op, op0, W = ops
    want = {"nla_12": {1, 2, 4}, "nla_2": {1, 2}, "pc_small": {1, 2, 4}}[name]
    assert want <= SEEN.get(name, set()), (name, SEEN.get(name))


@pytest.mark.parametrize("g", [1, 7, 256, 257])
def test_nla_sorter_plan(ops, g):
    name, op, op0, W = ops
    inp = routed(W, "uniform", 600, 1)
    y1 = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(600, W.H))
    verify(op, inp, y1)
    y0 = op0(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(600, W.H))
    assert op.status() == 0 and op0.status() == 0 and torch.equal(y1.view(torch.int16), y0.view(torch.int16))


@pytest.mark.parametrize("nla", [(8, 6, 3), (3, 3, 3), (2, 2, 3)])
def test_nla_depths(nla):
    W = inputs.make_weights("nla_12", "mxfp4", seed=1)
    op, op0 = make_op(W, 16, nla=nla), make_op(W, 16, nla=False)
    for routing, M, g in (("uniform", 40, 257), ("zipf", 16, 7), ("uniform", 5, None), ("uniform", 40, 1)):
        inp = routed(W, routing, M, 1)
        y1 = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H))
        y0 = op0(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H))
        verify(op, inp, y1)
        assert op.status() == 0 and torch.equal(y1.view(torch.int16), y0.view(torch.int16)), (nla, routing, M, g)


# ---- nla="gate1": the deep one-unit ring only in a call whose ranks hold at most one unit
def test_nla_gate1_where_it_applies():
    base = dict(H=7168, I=2048, E=256, K=8, w_dtype="fp4")
    c0, c = Z.ZMoeConfig(**base, BM=16, nla=False), Z.ZMoeConfig(**base, BM=16, nla="gate1")
    assert c.NLG and not c0.NLG and not Z.ZMoeConfig(**base, BM=16, nla=True).NLG
    # the ring of the gated one-unit sweep: 6 K steps in the build of the tag zmoe-r13 (g1x=False), 4 with g1x (on by default:
    # tests/kernel/test_one_unit_sweep.py)
    c6 = Z.ZMoeConfig(**base, BM=16, nla="gate1", g1x=False)
    assert c.g1x is True and [c.nla_la(n, 1) for n in (1, 2, 4, 8)] == [0, 0, 0, 0] and [c.nla_la(n, 1, True) for n in (1, 2, 4, 8)] == [4, 0, 0, 0]
    assert c6.NLG and [c6.nla_la(n, 1) for n in (1, 2, 4, 8)] == [0, 0, 0, 0] and [c6.nla_la(n, 1, True) for n in (1, 2, 4, 8)] == [6, 0, 0, 0]
    assert c.lds_bytes == c0.lds_bytes and c.GAP == c0.GAP
    assert not Z.ZMoeConfig(**base, BM=16, nla="gate1", kbytes="gate1").NLG and not Z.ZMoeConfig(**base, BM=16, nla="gate1", ksplit_on=True).NLG
    assert not Z.ZMoeConfig(**dict(base, w_dtype="bf16"), BM=16, nla="gate1").NLG
    for bm in (16, 32, 64, 128):  # the gated sweep exists only where the build-wide one-unit sweep does
        cb = Z.ZMoeConfig(**base, BM=bm, nla="gate1")
        assert cb.NLG == (Z.ZMoeConfig(**base, BM=bm, nla=True).nla_la(1, 1) > 0), bm
    # DeepSeek-V3 (32 units per tile) on 256 CUs under the grid rule: M 1 (up to 8 tiles) only
    for tiles, on in ((1, True), (8, True), (9, False), (12, False), (16, False), (17, False), (128, False)):
        assert Z.kb_gate(tiles * 32, Z.grid_rule(tiles, 32, 256), 1) == on, tiles


@pytest.fixture(scope="module", params=["nla_g", "nla_2", "nla_12"])
def gops(request):
    W = inputs.make_weights(request.param, "mxfp4", seed=1)
    op, op0 = make_op(W, 16, nla="gate1"), make_op(W, 16, nla=False)
    assert op.cfg.NLG and not op0.cfg.NLG
    assert op.cfg == Z.ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=16, w_dtype="fp4")  # ... which is the default build
    return request.param, op, op0, W


GATED = {}


@pytest.mark.parametrize("g", [1, 7, 255, 256, 257, None])
@pytest.mark.parametrize("M", [1, 2, 3, 4, 16, 64])
def test_nla_gate1_bits_of_the_default_build(gops, M, g):
    name, op, op0, W = gops
    c = op.cfg
    for routing, seed in (("uniform", 1), ("uniform", 2), ("zipf", 3)):
        inp = routed(W, routing, M, seed)
        both(op, inp, g)  # the fp64 reference; direct plan = sorter plan where they cut alike
        for direct in (True, False):
            y1 = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H), direct=direct)
            y0 = op0(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H), direct=direct)
            assert op.status() == 0 and op0.status() == 0
            assert torch.equal(y1.view(torch.int16), y0.view(torch.int16)), (name, routing, M, g, seed, direct)
        rows = torch.bincount(inp.topk_ids.flatten().long(), minlength=W.E)
        tiles = int(((rows + c.BM - 1) // c.BM).sum().item())
        ge = Z.grid_rule(tiles, c.U, c.CUS, c.CUS, c.SEAM) if g is None else max(1, min(g, tiles * c.U))
        GATED.setdefault(name, []).append(bool(Z.kb_gate(tiles * c.U, ge, 1)))  # host mirror of the kernel's choice (direct plan)
    assert op.fallbacks == 0 and op.retries == 0


def test_nla_gate1_calls_of_both_kinds(gops):
    """(after the test above: module order) the calls held both kinds: the gate taken (one-unit ranks) and not taken."""
    name, op, op0, W = gops
    on = GATED.get(name, [])
    assert any(on) and not all(on), (name, sum(on), len(on))


# ---- the default
def test_nla_default():
    assert {f.name: f.default for f in dataclasses.fields(Z.ZMoeConfig)}["nla"] is None  # None = "gate1" where the build can take it
    assert Z.TAG_VALUES["nla"] is False
    base = dict(H=7168, I=2048, E=256, K=8)
    for dt, bm in (("fp4", 16), ("fp4", 32), ("fp4", 64), ("fp4", 128), ("bf16", 16), ("bf16", 32), ("bf16", 64)):
        d = Z.ZMoeConfig(**base, BM=bm, w_dtype=dt)
        e = Z.ZMoeConfig(**base, BM=bm, w_dtype=dt, nla="gate1")
        has = e.NLG and e.g_slots(1) == (8, 4, 2, 1)  # the build has the gated chain (make_phases)
        assert has == ((dt, bm) in (("fp4", 16), ("fp4", 32))), (dt, bm)
        assert d.nla == ("gate1" if has else False) and d.NLG == has, (dt, bm, d.nla)
        assert d == Z.ZMoeConfig(**base, BM=bm, w_dtype=dt, nla="gate1" if has else False)
        for old in (False, ()):  # the earlier default, as TAG_VALUES and as `--cfg "nla=()"` name it
            t = Z.ZMoeConfig(**base, BM=bm, w_dtype=dt, nla=old)
            assert not t.nla and not t.NLG and [t.nla_la(n, 1, gt) for n in (1, 2, 4, 8) for gt in (False, True)] == [0] * 8
        t = Z.ZMoeConfig(**base, BM=bm, w_dtype=dt, **Z.TAG_VALUES)
        assert t.nla is False and not t.NLG
        # not together with the K-split levers (they take the one-unit pass); the other members stay
        for kw in (dict(ksplit_on=True), dict(kbytes="gate1"), dict(kbytes="gate"), dict(kbytes=True)):
            k = Z.ZMoeConfig(**base, BM=bm, w_dtype=dt, **kw)
            assert k.nla is False and not k.NLG and k.shadow == d.shadow and k.frontier == d.frontier, (dt, bm, kw)


def test_nla_gate1_no_one_unit_tile():
    """A tile of one unit (I 64) cannot be built where the gate exists: MXFP4 weights need I a multiple of 128 (KS), so a
    tile has at least two units, a call at least two (T >= 2), and a grid of one workgroup never takes the gate; the
    bf16 builds, which take I 64, have no deep sweep."""
    with pytest.raises(AssertionError):
        Z.ZMoeConfig(H=512, I=64, E=64, K=1, BM=16, w_dtype="fp4")
    c = Z.ZMoeConfig(H=512, I=128, E=64, K=1, BM=16, w_dtype="fp4")
    assert c.NLG and c.U == 2 and c.KS == 128
    assert not any(Z.kb_gate(tiles * c.U, 1, 1) for tiles in range(1, 65)) and Z.kb_gate(c.U, 2, 1)
    b = Z.ZMoeConfig(H=512, I=64, E=64, K=1, BM=16, w_dtype="bf16")
    assert b.U == 1 and b.nla is False and not b.NLG


def test_nla_gate1_smallest_grid(gops):
    """M 1 (T = K tiles x U units): the gate is taken from the grid g = T on (every rank one unit: the smallest grid that
    can take it) and not below (g = T - 1: one rank holds two units; g = 1: one workgroup holds all).  Bit for bit the
    build without the gate, both plans."""
    name, op, op0, W = gops
    c = op.cfg
    T = W.K * c.U
    for g in (1, T - 1, T, T + 1):
        for seed in (1, 2):
            inp = routed(W, "uniform", 1, seed)
            both(op, inp, g)
            for direct in (True, False):
                y1 = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(1, W.H), direct=direct)
                y0 = op0(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(1, W.H), direct=direct)
                assert op.status() == 0 and op0.status() == 0
                assert torch.equal(y1.view(torch.int16), y0.view(torch.int16)), (name, g, seed, direct)
        assert bool(Z.kb_gate(T, max(1, min(g, T)), 1)) == (g >= T), (name, g, T)
    assert op.fallbacks == 0 and op.retries == 0
