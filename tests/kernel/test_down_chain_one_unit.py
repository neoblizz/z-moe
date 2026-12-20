"""ZMoeConfig.dp1: the down phase of a one-unit piece of a one-row tile as one chain of its column passes.

Weights, scales and h are loaded into registers; there is no ring, no barrier and no progress store between the
column groups.  The reference build of the bit tests is g1x=False, dp1=False.

    python -m pytest tests/kernel/test_down_chain_one_unit.py
"""

import dataclasses
import gc

import pytest
import torch

from support import inputs
from zmoe.kernel import zmoe as Z
from test_decode_plans import nan_y
from test_any_grid import routed, verify
from test_mxfp4_weights import make_op

pytestmark = pytest.mark.gpu

inputs.SHAPES.setdefault("nla_g", (64, 2, 512, 128))  # 2 units per tile, 4 units at M 1: a grid of 7 has one-unit ranks
SKEW8 = ("p", "s", "e", "g", "d", "r", "k")
GS = [1, 2, 7, 64, 255, 256, 257, None]
OFF = dict(g1x=False, dp1=False, dpu=0)  # the reference build: the default of the tag zmoe-r13 (dpu=0: on by default)
MS = [1, 2, 3, 4, 16, 64]


def same(a, b):
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


_W = {}


def weights(name):
    """ONE weight set per shape for the whole file.  A DeepSeek-V3 MXFP4 set is 26.6 GiB on the GPU (bf16 masters 21 GiB,
    codes and scales 5.6 GiB) and a set that an input cache has seen stays alive with it.  Made anew per fixture and
    per test (six sets in test_down_chain.py, four in test_down_chain_one_unit.py) they exhausted the 288 GiB of an MI355X when the
    full suite ran both files in one process.  Same seed, same values: nothing a test
    compares changes."""
    if name not in _W:
        _W[name] = inputs.make_weights(name, "mxfp4", seed=1)
    return _W[name]


def _free():
    gc.collect()
    torch.cuda.empty_cache()


@pytest.fixture(scope="module", autouse=True)
def _release():
    """Behind the last test of the file: its weight sets and cached inputs go (also out of test_any_grid's `routed`
    cache, which keys them by the set), so the files behind it in the same process get the memory back."""
    yield
    import test_any_grid as m2

    ids = {id(w) for w in _W.values()}
    for k in [k for k in m2._CACHE if k[0] in ids]:
        del m2._CACHE[k]
    _RIN.clear()
    _W.clear()
    _free()


def test_dp1_where_it_applies():
    base = dict(H=7168, I=2048, E=256, K=8, w_dtype="fp4")
    assert {f.name: f.default for f in dataclasses.fields(Z.ZMoeConfig)}["dp1"] is None and Z.TAG_VALUES["dp1"] is False
    c0, c = Z.ZMoeConfig(**base, BM=16, dp1=False), Z.ZMoeConfig(**base, BM=16, dp1=True)
    assert not c0.dp1 and c.dp1 and c.pack and c.NLG and c == Z.ZMoeConfig(**base, BM=16)
    assert c.lds_bytes == c0.lds_bytes and c.GAP == c0.GAP and c.nbd(1) == c0.nbd(1) and c.ncp(1) == c0.ncp(1) == 7
    for dt, bm in (("fp4", 16), ("fp4", 32), ("fp4", 64), ("fp4", 128), ("bf16", 16), ("bf16", 32), ("bf16", 64)):
        kw = dict(dict(base, w_dtype=dt), BM=bm)
        d = Z.ZMoeConfig(**kw)
        # (the chain is the "dp" sweep's: the packed slab store, which the h32 build's LDS does not hold)
        assert d.dp1 is bool(d.NLG and d.pack) and d.dp1 == ((dt, bm) == ("fp4", 16)) and d.NLG == ((dt, bm) in (("fp4", 16), ("fp4", 32))), (dt, bm)
        assert Z.ZMoeConfig(**kw, **Z.TAG_VALUES).dp1 is False and Z.ZMoeConfig(**kw, dp1=False).dp1 is False
        if not d.NLG:  # a build without the gated chain cannot take the flag: that form of the chain is not built
            with pytest.raises(AssertionError, match="dp1 needs the gated chain"):
                Z.ZMoeConfig(**kw, dp1=True)
    for kw in (dict(nla=False), dict(nla=True), dict(nla=()), dict(ksplit_on=True), dict(kbytes="gate1"), dict(kbytes="gate")):
        assert Z.ZMoeConfig(**base, BM=16, **kw).dp1 is False and not Z.ZMoeConfig(**base, BM=16, **kw).NLG, kw
        with pytest.raises(AssertionError, match="dp1 needs the gated chain"):
            Z.ZMoeConfig(**base, BM=16, dp1=True, **kw)


@pytest.fixture(scope="module", params=["dsv3", "nla_g"])
def dops(request):
    _free()  # (the ops of the parameter before this one)
    W = weights(request.param)
    op, op0 = make_op(W, 16, dp1=True), make_op(W, 16, **OFF)  # op: the default build (g1x and dp1); op0: the tag zmoe-r13
    assert op.cfg.dp1 and op.cfg.g1x and not op0.cfg.dp1 and not op0.cfg.g1x and op.cfg == Z.ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=16, w_dtype="fp4")
    return request.param, op, op0, W


TAKEN = {}


def rin(W, routing, M, seed):
    if routing.startswith("replay:"):  # the captured decode routing (bench/inputs.py), cached as `routed` caches the others
        key = (id(W), routing, M, seed)
        if key not in _RIN:
            _RIN[key] = inputs.make_inputs(M, routing, weights=W, seed=seed)
        return _RIN[key]
    return routed(W, routing, M, seed)


_RIN = {}


def routings(name):
    return ("uniform", "replay:decode", "one-expert") if name == "dsv3" else ("uniform", "one-expert")  # (replay: E = r * 128)


def chain_taken(op, inp, g):
    """Host mirror of the kernel's choice, direct plan: one-unit ranks (the gated call) and a tile with one real row."""
    c = op.cfg
    rows = torch.bincount(inp.topk_ids.flatten().long(), minlength=c.E)
    tiles = int(((rows + c.BM - 1) // c.BM).sum().item())
    ge = Z.grid_rule(tiles, c.U, c.CUS, c.CUS, c.SEAM) if g is None else max(1, min(g, tiles * c.U))
    return bool(Z.kb_gate(tiles * c.U, ge, 1)) and bool((rows == 1).any().item())


@pytest.mark.parametrize("g", GS)
@pytest.mark.parametrize("M", MS)
def test_dp1_bits(dops, M, g):
    name, op, op0, W = dops
    for routing in routings(name):
        for seed in (1, 2):
            inp = rin(W, routing, M, seed)
            for direct in (True, False):
                y1 = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H), direct=direct)
                y0 = op0(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H), direct=direct)
                assert op.status() == 0 and op0.status() == 0
                assert same(y1, y0), (name, routing, M, g, seed, direct)
                if direct and seed == 1:
                    verify(op, inp, y1)
            TAKEN.setdefault(name, []).append(chain_taken(op, inp, g))
    assert op.fallbacks == 0 and op.retries == 0


def test_dp1_chain_taken(dops):
    name, op, op0, W = dops
    on = TAKEN.get(name, [])
    assert any(on) and not all(on), (name, sum(on), len(on))


@pytest.mark.parametrize("mask", [0b0101, 0b1000, 0b0111])
def test_dp1_skew(mask):
    for name in ("dsv3", "nla_g"):
        ref = sk = None
        _free()  # (the ops of the shape and of the test before)
        W = weights(name)
        ref, sk = make_op(W, 16, **OFF), make_op(W, 16, dp1=True, wskew=(mask, 5, SKEW8))
        for M, g in ((1, None), (1, 256), (1, 257), (1, 7), (2, 256), (3, 7), (4, 64), (16, None), (64, 255)):
            for routing in routings(name):
                inp = rin(W, routing, M, 3)
                y0 = ref(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H))
                for _ in range(2):
                    y1 = sk(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H))
                    assert sk.status() == 0 and same(y1, y0), (name, mask, M, routing, g)
        assert sk.retries == 0 and sk.fallbacks == 0
