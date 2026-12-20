"""ZMoeConfig.dpu: the down phase of a small piece as one chain, for more than one unit.

With dpu = n (4 or 8), a piece of 2, 4 .. n units of a direct-plan call that starts at a multiple of its size
takes its gate / up pass and then the K steps of its column passes in a straight line, with nothing in LDS.
dpu = 0 switches it off.

    python -m pytest tests/kernel/test_down_chain.py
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

inputs.SHAPES.setdefault("dpu_s", (64, 2, 1536, 512))  # E, K, H, I: 8 units per tile, 12 column blocks per wavefront, 2 column passes
SKEW8 = ("p", "s", "e", "g", "d", "r", "k")
GS = [1, 2, 7, 64, 255, 256, 257, None]
MS = [1, 2, 3, 4, 5, 8, 16, 64]
DPU = 8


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


def test_dpu_where_it_applies():
    base = dict(H=7168, I=2048, E=256, K=8, w_dtype="fp4")
    dflt = {f.name: f.default for f in dataclasses.fields(Z.ZMoeConfig)}
    assert dflt["dpu"] is None and Z.TAG_VALUES["dpu"] == 0 and "dpu_one" not in dflt  # None = 4 where the build has the chain
    n, c0, c4, c8 = Z.ZMoeConfig(**base, BM=16), Z.ZMoeConfig(**base, BM=16, dpu=0), Z.ZMoeConfig(**base, BM=16, dpu=4), Z.ZMoeConfig(**base, BM=16, dpu=8)
    assert n.dpu == 4 and n == c4 and n != c0 and c0.dpu == 0 and c0.DPU == 0 and c4.DPU == 4 and c8.DPU == 8 and c4.dp1 and c4.NLG
    t = Z.ZMoeConfig(**base, BM=16, **Z.TAG_VALUES)  # the first tag: none of the decode sweeps
    assert t.dpu == 0 and t.DPU == 0 and not t.NLG and t.g1x is False and t.dp1 is False
    for c in (c4, c8):  # no layout constant changes: the chain has nothing in LDS
        assert c.lds_bytes == c0.lds_bytes and c.GAP == c0.GAP and c.nbd(1) == c0.nbd(1) == 16 and c.ncp(1) == c0.ncp(1) == 7 and c.direct == c0.direct
    for bad in (1, 2, 3, 6, 16, -2, True):  # (2: a value that no test launched)
        with pytest.raises(AssertionError, match="dpu ="):
            Z.ZMoeConfig(**base, BM=16, dpu=bad)
    with pytest.raises(TypeError):  # an ablation that was tried is not a field
        Z.ZMoeConfig(**base, BM=16, dpu_one=True)
    for dt, bm in (("fp4", 16), ("fp4", 32), ("fp4", 64), ("fp4", 128), ("bf16", 16), ("bf16", 32), ("bf16", 64)):
        kw, has = dict(base, w_dtype=dt, BM=bm), (dt, bm) == ("fp4", 16)
        d, e = Z.ZMoeConfig(**kw), Z.ZMoeConfig(**kw, dpu=4)  # e: a build that has no chain takes the flag and ignores it
        assert d.dpu == d.DPU == (4 if has else 0) and e.DPU == (4 if has else 0), (dt, bm)
        assert d == (e if has else Z.ZMoeConfig(**kw, dpu=0)), (dt, bm)  # the default: the chain where the build has it, else flag off
        assert Z.ZMoeConfig(**kw, **Z.TAG_VALUES).dpu == 0 and Z.ZMoeConfig(**kw, dpu=0).DPU == 0, (dt, bm)
    for kw in (dict(nla=False), dict(nla=True), dict(ksplit_on=True), dict(kbytes="gate1"), dict(kbytes="gate"), dict(chain_on=True), dict(xdbg=("fw_post",)), dict(fit_on=True), dict(dump_h=True)):
        assert Z.ZMoeConfig(**base, BM=16, **kw).dpu == 0, kw  # the default resolves to off where the build has no chain
        assert Z.ZMoeConfig(**base, BM=16, dpu=4, **kw).DPU == 0, kw
    assert Z.ZMoeConfig(**base, BM=16, dp1=False).DPU == 4  # (the one-unit chain of dp1 is another flag)
    for kw in (dict(ktime=True), dict(ktime=True, kpass=True), dict(wskew=(5, 5, SKEW8))):  # the debug builds keep the default's chain
        assert Z.ZMoeConfig(**base, BM=16, **kw).DPU == 4, kw
    s = Z.ZMoeConfig(**dict(zip(("E", "K", "H", "I"), inputs.SHAPES["dpu_s"])), w_dtype="fp4", BM=16)
    assert s.dpu == 4 and s.DPU == 4 and s.U == 8 and s.nbd(1) == 12 and s.ncp(1) == 2
    assert c4.ncp(1) <= Z.DPU_MARK < 15  # kpass: slot DPU_MARK of a piece record is no pass's stamp (test_dpu_chain_marked_by_the_kernel)


@pytest.fixture(scope="module", params=[("dsv3", 8), ("dpu_s", 8), ("dsv3", 4)], ids=lambda p: f"{p[0]}-dpu{p[1]}")
def dops(request):
    name, n = request.param
    _free()  # (the ops of the parameter before this one)
    W = weights(name)
    op, op0 = make_op(W, 16, dpu=n), make_op(W, 16, dpu=0)  # op0: flag off, the rest of the default (dsv3: the kernel of the tag zmoe-r13b)
    assert op.cfg.DPU == n and op0.cfg.DPU == 0 and op0.cfg.dpu == 0
    assert (op.cfg == Z.ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=16, w_dtype="fp4")) == (n == 4)  # dpu=4 IS the default build
    return name, op, op0, W


TAKEN = {}
_RIN = {}


def rin(W, routing, M, seed):
    if routing.startswith("replay:"):  # the captured decode routing (bench/inputs.py), cached as `routed` caches the others
        key = (id(W), routing, M, seed)
        if key not in _RIN:
            _RIN[key] = inputs.make_inputs(M, routing, weights=W, seed=seed)
        return _RIN[key]
    return routed(W, routing, M, seed)


def routings(name):
    return ("uniform", "replay:decode", "one-expert") if name == "dsv3" else ("uniform", "one-expert")  # (replay: E = r * 128)


def mirror(cfg, ids, g, n):
    """Host mirror of the kernel's choice in a direct-plan call: slab index of a piece (tile + rank = the index of its
    kpass record) -> (rows of its tile, its units, the units of the chain it takes or 0).  Tiles: the active experts in
    rising order, BM rows each (the last: the rest)."""
    rows = torch.bincount(ids.flatten().long(), minlength=cfg.E).tolist()
    tr = [min(cfg.BM, r - i * cfg.BM) for r in rows if r for i in range((r + cfg.BM - 1) // cfg.BM)]
    out = {}
    for w, pieces in Z.schedule(len(tr), cfg.U, cfg.CUS if g is None else g, cfg.XCDS, g is None, cfg.CUS, cfg.SEAM):
        for st, a, b in pieces:
            u = b - a
            assert st + w not in out
            out[st + w] = (tr[st], u, u if u in (2, 4, 8) and u <= n and a % u == 0 else 0)
    return out


def chain_pieces(cfg, ids, g, n=DPU):
    """-> (pieces that take the chain as (rows of the tile, units), pieces that do not), by the host mirror."""
    m = mirror(cfg, ids, g, n).values()
    return [(r, u) for r, u, c in m if c], [(r, u) for r, u, c in m if not c]


@pytest.mark.parametrize("g", GS)
@pytest.mark.parametrize("M", MS)
def test_dpu_bits(dops, M, g):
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
            if op.cfg.direct_ok(M):
                on, off = chain_pieces(op.cfg, inp.topk_ids, g, op.cfg.DPU)
                TAKEN.setdefault((name, op.cfg.DPU), []).append((len(on), len(off), {u for _, u in on}, {min(r, 2) for r, _ in on}))
    assert op.fallbacks == 0 and op.retries == 0


def test_dpu_chain_taken(dops):
    name, op, op0, W = dops
    name = (name, op.cfg.DPU)
    t = TAKEN.get(name, [])
    assert t, name
    assert any(on and not off for on, off, _, _ in t), (name, "no call in which every piece takes the chain")
    assert any(off and not on for on, off, _, _ in t), (name, "no call in which no piece takes the chain")
    assert any(on and off for on, off, _, _ in t), (name, "no call that mixes both")
    assert {u for _, _, us, _ in t for u in us} == {u for u in (2, 4, 8) if u <= op.cfg.DPU}, name
    # chain pieces of tiles with one row and of tiles with several rows in ONE call
    assert any(rs == {1, 2} for _, _, _, rs in t), (name, "no call with chain pieces of one-row and of several-row tiles")


# (M, routing, seed, grid; None: the rule's): direct-plan calls of the DEFAULT configuration's kpass build
MARK_CALLS = [(M, r, s, g) for M in (2, 3, 4) for r in ("uniform", "replay:decode") for s in (1, 2) for g in (None, 256, 255, 64)]
MARK_CALLS += [(16, "uniform", s, g) for s in (1, 2) for g in (None, 256)] + [(1, "uniform", 1, g) for g in (None, 64)] + [(8, "uniform", 1, None)]


def test_dpu_chain_marked_by_the_kernel():
    _free()
    W = weights("dsv3")
    on, off = make_op(W, 16, ktime=True, kpass=True), make_op(W, 16, ktime=True, kpass=True, dpu=0)
    cfg = on.cfg
    assert cfg.DPU == 4 and cfg == Z.ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=16, w_dtype="fp4", ktime=True, kpass=True) and off.cfg.DPU == 0
    assert cfg.ncp(1) <= Z.DPU_MARK < 15  # the slot is no pass's stamp
    ref = make_op(W, 16, dpu=0)  # the production build without the flag: the bits of the stamped builds

    def marks(op, g):  # after a call: record -> the units the kernel stored in the mark slot; the records with a stamp
        rec = op.kt.pieces(cfg.CUS if g is None else g)
        return {i: int(v) for i, v in enumerate(rec[:, Z.DPU_MARK].tolist()) if v}, {i for i, v in enumerate(rec[:, 15].tolist()) if v}

    seen, calls = {0: 0, 2: 0, 4: 0}, dict(all=0, none=0, mixed=0)
    for M, routing, seed, g in MARK_CALLS:
        inp = rin(W, routing, M, seed)
        want = mirror(cfg, inp.topk_ids, g, cfg.DPU)
        chain = {i: c for i, (_, _, c) in want.items() if c}
        if M == 16 and g is None:  # the rule's grid at M 16: slices of 16 units, no chain piece (an explicit grid leaves 4-unit pieces at tile ends)
            assert not chain, ("M 16 at the rule's grid: the mirror names chain pieces; pick another draw", routing, seed)
        y0 = ref(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H))
        y1 = on(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H))
        assert on.status() == 0 and same(y1, y0), (M, routing, seed, g)
        got, ran = marks(on, g)
        assert ran == set(want), (M, routing, seed, g, "the piece records with a stamp are not the pieces of the host mirror", sorted(ran ^ set(want))[:8])
        assert got == chain, (M, routing, seed, g, "the kernel's marks are not the chain pieces of the host mirror", len(got), len(chain), sorted(set(got) ^ set(chain))[:8])
        y2 = off(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H))  # the same build without the flag: no mark at all
        got0, ran0 = marks(off, g)
        assert off.status() == 0 and same(y2, y0) and not got0 and ran0 == set(want), (M, routing, seed, g, len(got0))
        for _, _, c in want.values():
            seen[c] += 1
        calls["all" if len(chain) == len(want) else "mixed" if chain else "none"] += 1
    # not vacuous: the mirror named (and the kernel marked) chain pieces of both sizes, pieces off the chain, and calls of all three kinds
    assert seen[2] >= 256 and seen[4] >= 256 and seen[0] >= 256 and all(calls.values()), (seen, calls)
    # a sorter-plan call (direct=False) of the same inputs: no piece takes the chain, whatever its size
    inp = rin(W, "uniform", 4, 1)
    y0 = ref(inp.x, inp.topk_ids, inp.topk_w, g=256, y=nan_y(4, W.H), direct=False)
    y1 = on(inp.x, inp.topk_ids, inp.topk_w, g=256, y=nan_y(4, W.H), direct=False)
    got, ran = marks(on, 256)
    assert same(y1, y0) and not got and ran, ("sorter plan", len(got), len(ran))
    assert on.retries == 0 and on.fallbacks == 0 and off.retries == 0 and off.fallbacks == 0


@pytest.mark.parametrize("mask", [0b0101, 0b1000, 0b0111])
def test_dpu_skew(mask):
    for name in ("dsv3", "dpu_s"):
        ref = sk = None
        _free()  # (the ops of the shape and of the test before)
        W = weights(name)
        ref, sk = make_op(W, 16, dpu=0), make_op(W, 16, dpu=DPU, wskew=(mask, 5, SKEW8))
        took = 0
        for M, g in ((1, 64), (1, 1), (2, None), (2, 255), (3, None), (3, 256), (4, None), (4, 257), (5, None), (5, 255), (8, None), (8, 7), (16, 255), (64, 257)):
            for routing in routings(name):
                inp = rin(W, routing, M, 3)
                took += len(chain_pieces(sk.cfg, inp.topk_ids, g)[0])
                y0 = ref(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H))
                for _ in range(2):
                    y1 = sk(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H))
                    assert sk.status() == 0 and same(y1, y0), (name, mask, M, routing, g)
        assert took and sk.retries == 0 and sk.fallbacks == 0
