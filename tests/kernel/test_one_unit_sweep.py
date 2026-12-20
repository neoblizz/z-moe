"""ZMoeConfig.g1x: the one-unit sweep of the gated chain with a ring of 4 K steps, four interior steps per iteration.

It runs in the gate / up pass of a call whose ranks hold at most one unit (one-token decode).  The same loads,
reads and MFMAs in the same K order: the output has the bits of the build without it.

    python -m pytest tests/kernel/test_one_unit_sweep.py
"""

import dataclasses

import pytest
import torch

from support import inputs
from zmoe.kernel import zmoe as Z
from test_decode_plans import nan_y
from test_any_grid import routed, verify
from test_mxfp4_weights import make_op

pytestmark = pytest.mark.gpu

inputs.SHAPES.setdefault("g1x_a", (128, 8, 1536, 128))  # E, K, H, I: 2 units per tile, 12 K steps per gate / up pass
inputs.SHAPES.setdefault("g1x_b", (128, 4, 2176, 256))  # 4 units per tile, 17 K steps
SKEW8 = ("p", "s", "e", "g", "d", "r", "k")
ROUTINGS = (("uniform", 1), ("replay:decode", 2), ("one-expert", 3))


def inp_of(W, routing, M, seed):
    if routing.startswith("replay:"):
        key = ("g1x", id(W), routing, M, seed)
        if key not in _INP:
            _INP[key] = inputs.make_inputs(M, routing, weights=W, seed=seed)
        return _INP[key]
    return routed(W, routing, M, seed)


_INP = {}


def test_g1x_where_it_applies():
    assert {f.name: f.default for f in dataclasses.fields(Z.ZMoeConfig)}["g1x"] is None  # None = True where the build has the gated chain
    assert Z.TAG_VALUES["g1x"] is False
    base = dict(H=7168, I=2048, E=256, K=8)
    for dt, bm in (("fp4", 16), ("fp4", 32), ("fp4", 64), ("fp4", 128), ("bf16", 16), ("bf16", 32), ("bf16", 64)):
        d, c = Z.ZMoeConfig(**base, BM=bm, w_dtype=dt, g1x=False), Z.ZMoeConfig(**base, BM=bm, w_dtype=dt, g1x=True)  # (d: the tag zmoe-r13)
        n = Z.ZMoeConfig(**base, BM=bm, w_dtype=dt)  # the default: on where the build has the gated chain
        assert n.g1x is d.NLG and n == (c if d.NLG else d) and Z.ZMoeConfig(**base, BM=bm, w_dtype=dt, **Z.TAG_VALUES).g1x is False, (dt, bm)
        assert c.nla == d.nla and c.NLG == d.NLG and c.lds_bytes == d.lds_bytes and c.GAP == d.GAP, (dt, bm)
        assert d.nla_la(1, 1, True) == (6 if d.NLG else 0) and c.nla_la(1, 1, True) == (4 if d.NLG else 0), (dt, bm)
        assert [c.nla_la(n, 1) for n in (1, 2, 4, 8)] == [0, 0, 0, 0] and [c.nla_la(n, 1, True) for n in (2, 4, 8)] == [0, 0, 0]
        assert d.NLG == ((dt, bm) in (("fp4", 16), ("fp4", 32))), (dt, bm)
    # not in a build without the gated chain: nothing changes there
    for kw in (dict(nla=False), dict(nla=True), dict(ksplit_on=True), dict(kbytes="gate1")):
        a, b = Z.ZMoeConfig(**base, BM=16, w_dtype="fp4", **kw), Z.ZMoeConfig(**base, BM=16, w_dtype="fp4", g1x=True, **kw)
        assert a.g1x is False and a.dp1 is False, kw  # (the defaults resolve to off without the gated chain)
        assert not b.NLG and [b.nla_la(n, 1, gt) for n in (1, 2, 4) for gt in (False, True)] == [a.nla_la(n, 1, gt) for n in (1, 2, 4) for gt in (False, True)], kw


@pytest.fixture(scope="module", params=["g1x_a", "g1x_b"])
def xops(request):
    W = inputs.make_weights(request.param, "mxfp4", seed=1)
    op, op0 = make_op(W, 16, g1x=True), make_op(W, 16, g1x=False)  # (op: the default build; op0: g1x off, the rest of the default)
    assert op.cfg == Z.ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=16, w_dtype="fp4")
    assert op.cfg.NLG and op0.cfg.NLG and op.cfg.g1x and not op0.cfg.g1x
    assert op.cfg.nla_la(1, 1, True) == 4 and W.H // 128 - 4 >= 4  # the loop runs: at least one iteration of interior steps
    return request.param, op, op0, W


GATED = {}


@pytest.mark.parametrize("g", [1, 2, 7, 64, 255, 256, 257, None])
@pytest.mark.parametrize("M", [1, 2, 3, 4, 16, 64])
def test_g1x_bits_of_the_default_build(xops, M, g):
    name, op, op0, W = xops
    c = op.cfg
    for routing, seed in ROUTINGS:
        inp = inp_of(W, routing, M, seed)
        for direct in (True, False):
            y1 = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H), direct=direct)
            y0 = op0(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H), direct=direct)
            assert op.status() == 0 and op0.status() == 0
            assert torch.equal(y1.view(torch.int16), y0.view(torch.int16)), (name, routing, M, g, seed, direct)
        if g in (7, 256):
            verify(op, inp, y1)  # the fp64 reference
        rows = torch.bincount(inp.topk_ids.flatten().long(), minlength=W.E)
        tiles = int(((rows + c.BM - 1) // c.BM).sum().item())
        ge = Z.grid_rule(tiles, c.U, c.CUS, c.CUS, c.SEAM) if g is None else max(1, min(g, tiles * c.U))
        GATED.setdefault(name, []).append(bool(Z.kb_gate(tiles * c.U, ge, 1)))  # host mirror of the kernel's choice (direct plan)
    assert op.fallbacks == 0 and op.retries == 0


def test_g1x_calls_of_both_kinds(xops):
    """(after the test above: module order) the calls held both kinds: the gate taken (the new loop runs) and not taken."""
    name, op, op0, W = xops
    on = GATED.get(name, [])
    assert sum(on) >= 24 and not all(on), (name, sum(on), len(on))


@pytest.mark.parametrize("mask", [1, 14])
def test_g1x_skew(xops, mask):
    """The flagged build with the wavefronts of `mask` delayed 5 us behind every barrier and at the end of every K step
    (behind the read-ahead, in front of the next step's first load): bit for bit the default build, on calls that take
    the gate and calls that do not."""
    name, op, op0, W = xops
    sk = make_op(W, 16, g1x=True, wskew=(mask, 5, SKEW8))
    for M, g in ((1, 7), (1, 256), (1, None), (2, 64), (4, 257), (16, 255), (64, 256), (64, 7)):
        for routing, seed in ROUTINGS:
            inp = inp_of(W, routing, M, seed)
            y0 = op0(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H))
            for _ in range(2):
                y1 = sk(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H))
                assert sk.status() == 0 and torch.equal(y1.view(torch.int16), y0.view(torch.int16)), (name, mask, routing, M, g)
    assert sk.fallbacks == 0 and sk.retries == 0
