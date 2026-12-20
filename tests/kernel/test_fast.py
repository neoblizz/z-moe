"""ZMoeConfig.fast / ZMoeOp(fast=True): one switch, off by default, for the faster variant of the kernel.

The flag is a preset over existing fields, resolved per build; a field the caller names wins.  With MXFP4 weights
it sets slab_q15 at every tile height, pass_cut in the 16-row build and lock_on in the 64-row build.  With bf16
weights it changes nothing.  The tests check the preset per build, that the flag off is the default
configuration with the same bits, the results on the small shape and on DeepSeek-V3, and that small calls run the
default build.

    python -m pytest tests/kernel/test_fast.py
"""

import ast
import copy
import dataclasses
import gc
import inspect
import pickle

import pytest
import torch

from support import inputs
from zmoe.kernel import op as ZO
from zmoe.kernel import zmoe as Z
import goal_matrix as GM
from test_decode_plans import both, nan_y
from test_any_grid import routed, soak, verify
from test_mxfp4_weights import make_op

pytestmark = pytest.mark.gpu

inputs.SHAPES.setdefault("dec_k8", (64, 8, 256, 512))  # E, K, H, I: 8 units per tile (tests/kernel/test_half_precision_slab.py)
inputs.SHAPES.setdefault("pc_small", (160, 4, 512, 1024))  # 16 units per tile: 129 .. 150 tiles at M 80 / 90 (tests/kernel/test_pass_cut.py)
inputs.SHAPES.setdefault("lock_small", (128, 8, 256, 512))  # (tests/kernel/test_lock_rule.py)
S = dict(H=7168, I=2048, E=256, K=8)  # DeepSeek-V3
BUILDS = [("fp4", bm) for bm in (16, 32, 64, 128)] + [("bf16", bm) for bm in (16, 32, 64)]  # the default builds
LEVERS = ("slab_q15", "slab_cs", "pass_cut", "lock_on")  # what the preset is made of (slab_cs: with the q15 format)
PRESET = {("fp4", 16): ("slab_q15", "slab_cs", "pass_cut"), ("fp4", 32): ("slab_q15", "slab_cs"), ("fp4", 64): ("slab_q15", "slab_cs", "lock_on"), ("fp4", 128): ("slab_q15", "slab_cs")}  # bf16 weights: none
FORMAT = ("slab_q15", "slab_cs")  # the q15 format and its channel exponents: naming the format off takes the exponents with it
OPSET = {k: tuple(f for f in v if f != "slab_cs") for k, v in PRESET.items()}  # what ZMoeOp(fast=True) BUILDS on weights of one scale: the preset without the exponents = the fast builds of the tag zmoe-r14 (kernel/op.py _cs_word)
MS = (1, 16, 18, 19, 26, 27, 64, 256, 257, 512, 513, 1024, 1025, 4096)  # 18 | 19: the packed-slab op's line; 26 | 27: the fast op's own
HS = (16, 16, 16, 16, 16, 16, 16, 16, 32, 32, 64, 64, 128, 128)  # the op's tile height of each (fast or not)
PINS = pytest.mark.pins_default("fast", *LEVERS)  # a test that asserts the default value of these fields


def same(a, b):
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


def keys(op, Ms=MS):
    return [op._key(M, op.tile_height(M)) for M in Ms]


def levers(cfg):
    return tuple(f for f in LEVERS if getattr(cfg, f))


def cut_share(op, inp, g):
    """Units per share when this call takes the pass-aligned cut of the build (the kernel's rule by its host mirror,
    Z.pass_cut_share: the direct plan at the rule's grid, no more tiles than workgroups, a grid the rule does not
    align); 0: it does not, and the cut is the one of the build without pass_cut."""
    c = op.cfg
    if g is not None or not c.pcut or not c.direct_ok(inp.M):
        return 0
    cnt = torch.bincount(inp.topk_ids.flatten().long(), minlength=c.E)
    return Z.pass_cut_share(int(((cnt + c.BM - 1) // c.BM).sum()), c.U, c.CUS, c.pcut, c.CUS, c.SEAM)


def goal_status(inp, y):
    """The rule of tests/kernel/goal_matrix.py for one output: PASS (no element outside the tolerance), PASS(ties) (all of
    them explained as bf16 rounding ties of h, by its own explain_ties and limit), else FAIL."""
    ref = inp.reference()
    q, nbad, nan, _ = GM.measure(y, ref)
    if nan:
        return "FAIL", q, nbad
    if nbad == 0:
        return "PASS", q, nbad
    adj, _, _, far, failed = GM.explain_ties(inp, y, ref)
    return ("PASS(ties)" if GM.measure(y, adj)[1] == 0 and not failed and far <= GM.FAR else "FAIL"), q, nbad


# ------------------------------------------------------------------------------------------- no launch
@PINS
def test_flag_off_is_the_default_configuration():
    d = {f.name: f.default for f in dataclasses.fields(Z.ZMoeConfig)}
    assert d["fast"] is False and all(d[f] is False for f in LEVERS) and "fast" not in Z.TAG_VALUES
    for dt, bm in BUILDS:
        kw = dict(S, BM=bm, w_dtype=dt)
        a, b = Z.ZMoeConfig(**kw), Z.ZMoeConfig(fast=False, **kw)
        assert a == b and hash(a) == hash(b) and a.fast is False and a._fast_fields() == () and levers(a) == ()
        assert a.slab_half is None and a.pcut == 0 and not a.LOCK and not a.GAP and a.frontier is True, (dt, bm)
        assert Z.ZMoeConfig(**kw, **Z.TAG_VALUES) == Z.ZMoeConfig(fast=False, **kw, **Z.TAG_VALUES)
        for f in LEVERS:  # each existing field alone is what it was: the flag is not in it
            c = Z.ZMoeConfig(**kw, **{f: True})
            assert levers(c) == (f,) and c.fast is False
    for kw in ({}, dict(fast=False)):  # the op without the flag: one build per height, nothing packed
        op = ZO.ZMoeOp(w_dtype="fp4", **S, **kw)
        assert not op.fast and not op.twin and not op.packed_slab and not any(op.packs(M) for M in MS) and keys(op) == list(HS)
        assert all(Z.ZMoeConfig(BM=bm, **op.kw) == Z.ZMoeConfig(BM=bm, w_dtype="fp4", **S) for bm in set(HS))
    q = ZO.ZMoeOp(w_dtype="fp4", slab_q15=True, **S)  # a packed slab named without the flag: the op as before
    assert q.twin and q.packed_slab and not q.fast and [q.packs(M) for M in MS] == [False] * 3 + [True] * 11  # its line stays: M H > 512 CUS, M 19
    assert keys(q) == [(16, "fp32")] * 3 + list(HS[3:]) and q.line == ZO.PACK_LINE == 512


def test_preset_per_build():
    for dt, bm in BUILDS:
        kw = dict(S, BM=bm, w_dtype=dt)
        f, want = Z.ZMoeConfig(fast=True, **kw), PRESET.get((dt, bm), ())
        assert f.fast is True and levers(f) == want, (dt, bm, levers(f))
        named = {k: True for k in want}
        # the preset IS the existing fields: named by hand, without the flag, they give the same configuration
        assert dataclasses.replace(f, fast=False) == Z.ZMoeConfig(fast=False, **kw, **named), (dt, bm)
        assert f.slab_half == ("q15" if want else None) and f.pcut == (4 if "pass_cut" in want else 0) and bool(f.LOCK) is ("lock_on" in want)
        assert f.frontier is (not want) and f.GAP is bool(want) and f.slab_bytes == bm * S["H"] * (2 if want else 4)
        assert copy.deepcopy(f) == f and pickle.loads(pickle.dumps(f)) == f and dataclasses.replace(f) == f and hash(dataclasses.replace(f)) == hash(f)
    p = Z.ZMoeConfig(7168, 2048, 256, 8, 16, "fp4", fast=True)  # positional arguments are named arguments
    assert levers(p) == PRESET["fp4", 16] and levers(Z.ZMoeConfig(7168, 2048, 256, 8, 16, "bf16", fast=True)) == ()
    # the build functions read the existing fields only: `fast` is read in ONE place of the kernel module, the preset
    reads = [n for mod in (Z, *Z.PARTS) for n in ast.walk(ast.parse(inspect.getsource(mod))) if isinstance(n, ast.Attribute) and n.attr == "fast"]
    assert len(reads) == 1 and "self.fast" in inspect.getsource(Z.ZMoeConfig._fast_fields)
    # other shapes: by the build's structure, never an assertion the plain build does not have
    for sh in (dict(H=256, I=512, E=128, K=8), dict(H=7168, I=256, E=256, K=8), dict(H=1536, I=384, E=16, K=4), dict(H=512, I=1024, E=160, K=4), dict(H=2048, I=768, E=128, K=8)):
        for bm in (16, 32, 64, 128):
            assert levers(Z.ZMoeConfig(fast=True, BM=bm, w_dtype="fp4", **sh)) == PRESET["fp4", bm], (sh, bm)
    for bad in (dict(S, H=7100), dict(S, BM=48), dict(S, w_dtype="x"), dict(S, I=100)):  # a shape the build refuses keeps its message
        msg = []
        for fast in (True, False):
            with pytest.raises(AssertionError) as e:
                Z.ZMoeConfig(fast=fast, **dict(dict(w_dtype="fp4", BM=16), **bad))
            msg.append(str(e.value))
        assert msg[0] == msg[1], msg


def test_named_field_wins():
    for dt, bm in BUILDS:
        kw = dict(S, BM=bm, w_dtype=dt)
        want = PRESET.get((dt, bm), ())
        for f in LEVERS:
            off = Z.ZMoeConfig(fast=True, **kw, **{f: False})
            assert getattr(off, f) is False and levers(off) == tuple(x for x in want if x != f and not (f == "slab_q15" and x == "slab_cs")), (dt, bm, f)  # (the exponents go with their format)
            on = Z.ZMoeConfig(fast=True, **kw, **{f: True})
            assert getattr(on, f) is True and set(levers(on)) == set(want) | {f}, (dt, bm, f)
        none = Z.ZMoeConfig(fast=True, **kw, **{f: False for f in LEVERS})  # everything named off: the default build but for the flag
        assert dataclasses.replace(none, fast=False) == Z.ZMoeConfig(fast=False, **kw)
    kw = dict(S, BM=64, w_dtype="fp4")
    assert Z.ZMoeConfig(fast=True, slab_q15=False, **kw).slab_half is None and Z.ZMoeConfig(fast=True, slab_q15=False, **kw).slab_bytes == 64 * 7168 * 4
    assert Z.ZMoeConfig(fast=True, slab_f16=True, **kw).slab_half == "f16" and Z.ZMoeConfig(fast=True, slab_bf16=True, **kw).slab_half == "bf16"  # another format named
    fr = Z.ZMoeConfig(fast=True, frontier=True, **kw)  # the frontier named: it has no half-size slab
    assert fr.frontier is True and fr.slab_half is None and Z.ZMoeConfig(fast=True, frontier=False, **kw).slab_half == "q15"
    assert levers(Z.ZMoeConfig(fast=True, dump_h=True, **dict(kw, BM=16))) == ()  # a debug build that cannot take them
    r = dataclasses.replace(Z.ZMoeConfig(fast=True, **dict(kw, BM=16)), slab_q15=False)  # a copy names every field: nothing comes back
    assert r.fast is True and levers(r) == ("slab_cs", "pass_cut") and not r.CS and r.slab_half is None and r.frontier is False  # (resolved values travel with a copy: the cut too, and the exponents' field, which no build reads without q15)
    pc, lk = Z.ZMoeConfig(fast=True, pass_cut=True, **dict(kw, BM=16)), Z.ZMoeConfig(fast=True, lock_on=True, **kw)  # a lever of the preset named on: the same build
    assert levers(pc) == ("slab_q15", "slab_cs", "pass_cut") and pc.pcut == 4 and levers(lk) == ("slab_q15", "slab_cs", "lock_on") and lk.LOCK
    assert pc == Z.ZMoeConfig(fast=True, **dict(kw, BM=16)) and lk == Z.ZMoeConfig(fast=True, **kw)
    for bm, f in ((32, "pass_cut"), (128, "pass_cut"), (32, "lock_on"), (128, "lock_on"), (16, "lock_on"), (64, "pass_cut")):  # ... where the preset leaves it out: one name away
        assert set(levers(Z.ZMoeConfig(fast=True, **dict(kw, BM=bm), **{f: True}))) == set(PRESET["fp4", bm]) | {f}


def test_preset_never_refuses_a_build():
    """Over shapes, tile heights, weight types and other fields named next to the flag: a configuration the build
    accepts without the flag it accepts with it; one it refuses, it refuses with the same message; bf16 weights
    never change.  (The preset drops what a build cannot take instead of meeting an assertion of __post_init__.)"""
    shapes = [S, dict(S, I=256), dict(S, E=384), dict(H=256, I=512, E=128, K=8), dict(H=1536, I=384, E=16, K=4), dict(H=256, I=2048, E=8, K=2), dict(H=512, I=1024, E=160, K=4), dict(H=4096, I=1536, E=128, K=8)]
    extras = [dict(), dict(chain_on=True), dict(fit_on=True), dict(ksplit_on=True), dict(pass_cut=True), dict(lock_on=True), dict(kbytes="gate1"), dict(share_n=2), dict(dump_h=True), dict(ktime=True),
              dict(frontier=True), dict(frontier=False), dict(slab_blk=False), dict(slab_blk=("sl",)), dict(slab_blk=("sl64",)), dict(slab_blk=("sl32", "pr", "hk")), dict(Z.TAG_VALUES), dict(chain_on=True, bal_on=True),
              dict(chain_on=True, bal_on=True, bal_fb=True), dict(slab_f16=True), dict(slab_bf16=True), dict(slab_q15=True), dict(slab_q15=False), dict(zreg=False), dict(SEAM=None), dict(dup_check=False),
              dict(plan_one=False), dict(nla=False), dict(dpu=0), dict(dpu=8), dict(g1x=False, dp1=False), dict(ktime=True, kpass=True), dict(pad=8), dict(lds_sync=False), dict(arg_gap=False)]  # fmt: skip
    n = took = 0
    for sh in shapes:
        for ex in extras:
            for dt, bm in [(d, b) for d in ("fp4", "bf16") for b in (16, 32, 64, 128)]:
                kw, got = dict(sh, BM=bm, w_dtype=dt, **ex), []
                for fast in (False, True):
                    try:
                        got.append(Z.ZMoeConfig(fast=fast, **kw))
                    except (AssertionError, ValueError) as e:
                        got.append(str(e))
                a, f = got
                assert isinstance(a, str) == isinstance(f, str) and (a == f if isinstance(a, str) else True), (kw, a, f)
                if not isinstance(a, str):
                    n += 1
                    took += f.slab_q15 and not a.slab_q15
                    assert dt == "fp4" or dataclasses.replace(f, fast=False) == a, kw
                    assert set(levers(f)) - set(levers(a)) <= set(PRESET.get((dt, bm), ())), kw
    assert n > 1500 and took > 600, (n, took)


def test_op_resolves_the_flag_per_call():
    fast, plain = ZO.ZMoeOp(w_dtype="fp4", fast=True, **S), ZO.ZMoeOp(w_dtype="fp4", fast=False, **S)
    assert fast.fast and fast.twin and not fast.packed_slab and [fast.tile_height(M) for M in MS] == list(HS) == [plain.tile_height(M) for M in MS]
    assert [fast.packs(M) for M in MS] == [False] * 5 + [True] * 9  # M H > 736 CUS (FAST_LINE): M 27 on DeepSeek-V3; M 19 - 26 run the default build
    assert keys(fast) == [(16, "fp32")] * 5 + list(HS[5:])
    assert fast.line == ZO.FAST_LINE == 736 and plain.line == ZO.PACK_LINE and 26 * S["H"] <= ZO.FAST_LINE * 256 < 27 * S["H"] and not plain.twin
    assert [M for M in range(1, 300) if fast.packs(M)] == list(range(27, 300)) and [fast.packs(M) for M in (5, 10, 13, 14)] == [False] * 4
    assert [M for M in range(1, 40) if ZO.ZMoeOp(w_dtype="fp4", fast=True, CUS=128, **S).packs(M)] == list(range(14, 40))  # the line scales with the CU count
    assert [M for M in (512, 736, 737, 800) if ZO.ZMoeOp(w_dtype="fp4", fast=True, **dict(S, H=256)).packs(M)] == [737, 800]  # ... and with H
    for bm in set(HS):
        assert fast._plain_cfg(bm) == Z.ZMoeConfig(fast=False, BM=bm, w_dtype="fp4", **S) and not fast._plain(bm)  # below the line: the default build
        assert levers(Z.ZMoeConfig(BM=bm, **fast.kw)) == PRESET["fp4", bm]
        assert dataclasses.replace(Z.ZMoeConfig(BM=bm, **fast.kw), fast=False) == Z.ZMoeConfig(BM=bm, w_dtype="fp4", fast=False, **{f: True for f in PRESET["fp4", bm]}, **S)  # above: the build of the preset's fields
    q = ZO.ZMoeOp(w_dtype="fp4", fast=True, **{f: False for f in LEVERS}, **S)  # the preset's fields named off: ONE build per height, the default's
    assert keys(q) == [(h, "fp32") for h in HS] and all(q._plain(h) and q._plain_cfg(h) == Z.ZMoeConfig(fast=False, BM=h, w_dtype="fp4", **S) for h in set(HS))
    q = ZO.ZMoeOp(w_dtype="fp4", fast=True, slab_q15=False, **S)  # the format alone named off: fp32 partials, the cuts stay where the preset has them
    assert all(Z.ZMoeConfig(BM=h, **q.kw).slab_half is None and levers(Z.ZMoeConfig(BM=h, **q.kw)) == tuple(x for x in PRESET["fp4", h] if x not in FORMAT) for h in set(HS))
    assert [q._plain(h) for h in (16, 32, 64, 128)] == [False, True, False, True] and all(q._plain_cfg(h) == Z.ZMoeConfig(fast=False, BM=h, w_dtype="fp4", **S) for h in set(HS))
    assert keys(q) == [(16, "fp32")] * 5 + [16] * 3 + [(32, "fp32")] * 2 + [64] * 2 + [(128, "fp32")] * 2
    c = ZO.ZMoeOp(w_dtype="fp4", fast=True, pass_cut=True, **S)  # a lever named next to the flag is in every build of the op
    assert keys(c) == keys(fast) and levers(Z.ZMoeConfig(BM=16, **c.kw)) == ("slab_q15", "slab_cs", "pass_cut") and levers(c._plain_cfg(16)) == ("pass_cut",)
    assert levers(Z.ZMoeConfig(BM=32, **c.kw)) == ("slab_q15", "slab_cs", "pass_cut") and levers(Z.ZMoeConfig(BM=64, **c.kw)) == ("slab_q15", "slab_cs", "pass_cut", "lock_on")
    b = ZO.ZMoeOp(w_dtype="bf16", fast=True, **S)  # bf16 weights: the preset is empty, ONE build per height, the default's
    assert keys(b) == [(min(h, 64), "fp32") for h in HS] and all(b._plain_cfg(h) == Z.ZMoeConfig(fast=False, BM=h, w_dtype="bf16", **S) for h in (16, 32, 64))
    f16 = ZO.ZMoeOp(w_dtype="fp4", fast=True, slab_f16=True, **S)  # another slab format named next to the flag: that format, and the plain twin below the line
    assert Z.ZMoeConfig(BM=16, **f16.kw).slab_half == "f16" and f16._plain_cfg(16) == Z.ZMoeConfig(fast=False, BM=16, w_dtype="fp4", **S) and keys(f16) == keys(fast)


def test_op_line_by_the_channel_tables():
    """No launch.  ZMoeOp(fast=True) picks its builds and its line BY THE WEIGHTS, from the
    word of the header of its channel tables: 0 (one scale): the builds without the exponents, FAST_LINE; bit 1 alone
    (the layer has exponents): the builds with them, FAST_LINE_CS; bit 0 (an expert has factors of its own):
    FAST_LINE_OWN; before a table exists (and in an op without weights): FAST_LINE.  Only where the PRESET gave the
    builds the exponents: slab_cs named next to the flag (True, 2, 3, False) is the caller's and keeps FAST_LINE."""
    import types

    first = lambda line: line * 256 // S["H"] + 1  # noqa: E731  (the first M of M H > line CUS on DeepSeek-V3)
    assert ZO.FAST_LINE < ZO.FAST_LINE_CS <= ZO.FAST_LINE_OWN and first(ZO.FAST_LINE) == 27 < first(ZO.FAST_LINE_CS) <= first(ZO.FAST_LINE_OWN) <= 64
    fast = ZO.ZMoeOp(w_dtype="fp4", fast=True, **S)
    assert fast._csw is None and fast._cst is None and fast._csv is None and not fast._has_w and fast._m0 == 27 and all(fast._cs_follows(h) for h in (16, 32, 64, 128))
    assert keys(fast) == [(16, "fp32")] * 5 + list(HS[5:]) and fast._csw is None and not fast._ops  # an op without weights: nothing is made, FAST_LINE
    for kw in (dict(slab_cs=True), dict(slab_cs=2), dict(slab_cs=3), dict(slab_cs=False), dict(slab_q15=False), dict(fast=False, slab_q15=True, slab_cs=True)):
        o = ZO.ZMoeOp(w_dtype="fp4", **dict(dict(fast=True), **kw), **S)
        assert not any(o._cs_follows(h) for h in (16, 32, 64, 128)) and o.line == (ZO.FAST_LINE if o.fast else ZO.PACK_LINE), kw
    assert not any(ZO.ZMoeOp(w_dtype="bf16", fast=True, **S)._cs_follows(h) for h in (16, 32, 64))
    cs16 = Z.ZMoeConfig(BM=16, w_dtype="fp4", fast=True, **S)
    for word, line in ((0, ZO.FAST_LINE), (2, ZO.FAST_LINE_CS), (3, ZO.FAST_LINE_OWN), (1, ZO.FAST_LINE_OWN)):
        o = ZO.ZMoeOp(w_dtype="fp4", fast=True, **S)
        o._bm[5] = (16, "fp32")
        hold = types.SimpleNamespace(_csh=dict(word=word), _csv=(3, 4), cfg=cs16, _pending=0)  # (what _cs_learn keeps: the q15 build with the exponents that made the tables)
        plain, other = types.SimpleNamespace(cfg=dataclasses.replace(cs16, slab_cs=False), _pending=0), types.SimpleNamespace(cfg=dataclasses.replace(cs16, BM=32), _pending=0)
        o._cst, o._ops[16], o._ops[32], o._ops[16, "fp32"] = hold, plain, other, "twin"
        o._cs_word()
        m = first(line)
        assert o.line == line and o._csw == word and o._csv == (3, 4) and not o._bm and [M for M in range(1, 300) if o.packs(M)] == list(range(m, 300)), word
        assert keys(o, (26, m - 1, m, 4096)) == [(16, "fp32"), (16, "fp32"), 16, 128], word  # below the line in force: the default build
        if word == 0:  # one scale: the builds without the exponents stay, the one with them goes; the holder is not a build of the op
            assert o._ops == {16: plain, (16, "fp32"): "twin"}
        else:  # exponents: the builds without them go; the holder is the build of its height
            assert o._ops == {16: hold, 32: other, (16, "fp32"): "twin"}
        hold._csh["word"] = 0  # the tables made again for weights of one scale: the line and the builds come back
        o._cs_word()
        assert o.line == ZO.FAST_LINE and o._csw == 0 and all(not b.cfg.CS for k, b in o._ops.items() if type(k) is int)


def test_cut_levers_by_structure():
    """The two cut levers join by what the build IS, never by a token count: pass_cut where it is the 16-row build and
    its calls plan by themselves (the direct plan), lock_on where it is the 64-row build and the lock sorter has a
    lane per expert; neither next to another plan tail, neither in a build that cannot take it."""
    kw = dict(S, w_dtype="fp4")
    f16, f64 = Z.ZMoeConfig(fast=True, BM=16, **kw), Z.ZMoeConfig(fast=True, BM=64, **kw)
    assert f16.pass_cut and f16.direct and f16.pcut == 4 and not f16.lock_on and not f16.LOCK
    assert f64.lock_on and f64.LOCK and f64.P1 and not f64.pass_cut and f64.pcut == 0
    assert all(not getattr(Z.ZMoeConfig(fast=True, BM=bm, **kw), f) for bm in (32, 128) for f in ("pass_cut", "lock_on"))
    assert all(levers(Z.ZMoeConfig(fast=True, BM=bm, w_dtype="bf16", **S)) == () for bm in (16, 64))
    assert Z.ZMoeConfig(fast=True, BM=64, **dict(kw, E=384)).lock_on is False  # (a lane per expert)
    for other in (dict(chain_on=True), dict(fit_on=True), dict(chain_on=True, bal_on=True)):  # another plan tail named: its plan
        assert Z.ZMoeConfig(fast=True, BM=64, **kw, **other).lock_on is False, other
    assert Z.ZMoeConfig(fast=True, BM=16, dump_h=True, **kw).pass_cut is False  # (a debug build without the direct plan)
    # lock_on changes plan kernels only: the compute kernel's configuration is the q15 build's
    assert dataclasses.replace(f64, fast=False, lock_on=False) == Z.ZMoeConfig(BM=64, slab_q15=True, slab_cs=True, **kw) and f64.GAP and not f64.frontier
    # the op: the cut from M 27 to 256 (its line: test_op_resolves_the_flag_per_call), the rule from M 513 to 1024; below M 27 the build of fast=False
    op = ZO.ZMoeOp(fast=True, **kw)
    assert [levers(Z.ZMoeConfig(BM=op.tile_height(M), **op.kw)) for M in (19, 64, 256, 300, 512, 576, 1024, 1536)] == [PRESET["fp4", h] for h in (16, 16, 16, 32, 32, 64, 64, 128)]
    assert levers(op._plain_cfg(16)) == () and levers(op._plain_cfg(64)) == ()


# ------------------------------------------------------------------------------------------- launches
def _free():
    gc.collect()
    torch.cuda.empty_cache()


def _forget(*Ws):
    """The inputs tests/kernel/test_any_grid.py's `routed` cached for these weight sets (they keep the set alive)."""
    import test_any_grid as m2

    ids = {id(w) for w in Ws}
    for k in [k for k in m2._CACHE if k[0] in ids]:
        del m2._CACHE[k]


@pytest.fixture(scope="module")
def small():
    """Small shape, MXFP4: the fast build of height 16 (q15 partials) and the default build on the same weights."""
    W = inputs.make_weights("dec_k8", "mxfp4", seed=1)
    op = make_op(W, 16, fast=True)
    ref = Z.ZMoe(Z.ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=16, w_dtype="fp4", fast=False), share=op)
    assert levers(op.cfg) == PRESET["fp4", 16] and op.cfg.slab_half == "q15" and op.cfg.pcut == 4 and levers(ref.cfg) == () and ref.cfg.slab_half is None
    yield op, ref, W
    _forget(W)
    del op, ref, W
    _free()


@pytest.fixture(scope="module")
def dsv3():
    W = inputs.make_weights("dsv3", "mxfp4", False, 0)
    kw = dict(H=W.H, I=W.I, E=W.E, K=W.K, w_dtype="fp4", packed=inputs.preshuffle_mxfp4(W))
    fast, plain = ZO.ZMoeOp(fast=True, **kw), ZO.ZMoeOp(fast=False, **kw)
    yield fast, plain, W
    del fast, plain, kw, W
    _free()


@PINS
def test_flag_off_same_bits():
    """ZMoeOp(fast=False) is ZMoeOp(): the same configuration of every build it makes and the same bits."""
    W = inputs.make_weights("dec_k8", "mxfp4", seed=1)
    kw = dict(H=W.H, I=W.I, E=W.E, K=W.K, w_dtype="fp4", packed=inputs.preshuffle_mxfp4(W))
    a, b = ZO.ZMoeOp(**kw), ZO.ZMoeOp(fast=False, **kw)
    for routing, M, g in (("uniform", 5, None), ("uniform", 40, None), ("zipf", 300, 256), ("uniform", 700, None)):
        inp = routed(W, routing, M, 1)
        ya, yb = a(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H)), b(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H))
        assert same(ya, yb) and a._last.cfg == b._last.cfg and a.build_for(M) is a._last and levers(a._last.cfg) == ()
        verify(a._last, inp, ya)
    assert set(a._ops) == set(b._ops) and all(type(k) is int for k in a._ops) and a.status() == 0 and b.status() == 0
    _forget(W)


@pytest.mark.parametrize("g", GM.GS + [None])
def test_fast_small_shape_grids(small, g):
    """The fast build of height 16 against the fp64 reference (0 elements outside), direct plan and sorter plan
    (bit-equal where they cut alike: tests/kernel/test_decode_plans.py both), at the goal matrix's grids and at the rule's (None); every
    call twice with equal bits.  A call that takes the pass-aligned cut of the build (the rule's grid only: cut_share)
    is cut by the direct plan as the sorter plan never cuts: there both are held to the reference."""
    op, ref, W = small
    for routing, M in (("uniform", 1), ("uniform", 2), ("uniform", 5), ("zipf", 16), ("one-expert", 7), ("uniform", 40), ("one-expert", 100), ("uniform", 200)):
        for seed in (1, 2):
            inp = routed(W, routing, M, seed)
            if cut_share(op, inp, g):
                assert g is None
                for direct in (True, False):
                    verify(op, inp, op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H), direct=direct))
            else:
                both(op, inp, g)
            y = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H))
            assert same(y, op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H))), (routing, M, seed)
    for routing, M in (("uniform", 300), ("zipf", 600)):  # sorter plan only
        inp = routed(W, routing, M, 1)
        y = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H))
        verify(op, inp, y)
        assert same(y, op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H))), (routing, M)
    assert op.status() == 0 and op.retries == 0 and op.fallbacks == 0 and op.wide_fallbacks == 0


@pytest.mark.parametrize("g", [1, 7, 256, 257, None])
def test_fast_repeats(small, g):
    """Two inputs alternating back to back, unchecked (tests/kernel/test_any_grid.py soak: a slab slot left over from the other
    input would show): every repeat of an input has the bits of its first launch, each within the tolerance."""
    op, ref, W = small
    for M in (16, 300):
        soak(op, routed(W, "uniform", M, 1), routed(W, "zipf", M, 2), g, reps=12)
    assert op.status() == 0 and op.retries == 0 and op.wide_fallbacks == 0


def test_named_field_gives_its_build(small):
    """A field named next to the flag is the caller's: with the preset's fields of this height named off (slab_q15,
    pass_cut) the build is the default one: its bits, call by call, where the fast build's differ."""
    op, ref, W = small
    off = Z.ZMoe(Z.ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=16, w_dtype="fp4", fast=True, slab_q15=False, pass_cut=False), share=op)
    assert off.cfg.fast and off.cfg.slab_half is None and dataclasses.replace(off.cfg, fast=False) == ref.cfg
    differ = 0
    for routing, M, seed in (("uniform", 5, 1), ("uniform", 40, 1), ("uniform", 200, 1), ("zipf", 300, 1), ("zipf", 600, 1)):
        inp = routed(W, routing, M, seed)
        y0, y1, yf = (b(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(M, W.H)) for b in (ref, off, op))
        assert same(y0, y1), (routing, M)
        differ += not same(yf, y0)
    assert differ >= 2 and all(b.status() == 0 for b in (ref, off, op))


def test_fast_takes_the_pass_cut():
    """The fast build of height 16 takes the pass-aligned cut where the grid rule does not align (129 .. 150 tiles on
    256 workgroups: the shape of tests/kernel/test_pass_cut.py), and it IS the build of its two fields named by hand: equal
    bits in the calls that take the cut and in those that do not, each within the tolerance and twice the same;
    where the cut is not taken the bits are those of the q15 build without the lever."""
    W = inputs.make_weights("pc_small", "mxfp4", seed=1)
    kw = dict(H=W.H, I=W.I, E=W.E, K=W.K, BM=16, w_dtype="fp4")
    op = make_op(W, 16, fast=True)
    named, q15 = Z.ZMoe(Z.ZMoeConfig(slab_q15=True, slab_cs=True, pass_cut=True, **kw), share=op), Z.ZMoe(Z.ZMoeConfig(slab_q15=True, **kw), share=op)  # (q15: plain, no exponents: weights of one scale give its bits)
    assert levers(op.cfg) == PRESET["fp4", 16] and dataclasses.replace(op.cfg, fast=False) == named.cfg and q15.cfg.pcut == 0
    taken = other = 0
    for M, seed in ((80, 1), (80, 2), (90, 3), (100, 4), (72, 1), (5, 1), (40, 1), (200, 1)):
        inp = routed(W, "uniform", M, seed)
        y = op(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(M, W.H))
        verify(op, inp, y)
        assert same(y, named(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(M, W.H))) and same(y, op(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(M, W.H))), (M, seed)
        yq = q15(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(M, W.H))
        if cut_share(op, inp, None):
            taken += 1
            other += not same(y, yq)
            verify(q15, inp, yq)
        else:
            assert same(y, yq), (M, seed)
    assert taken >= 4 and other >= 3, (taken, other)
    assert all(b.status() == 0 and b.retries == 0 and b.fallbacks == 0 and b.wide_fallbacks == 0 for b in (op, named, q15))
    _forget(W)
    del op, named, q15, W
    _free()


def test_fast_locks():
    """The fast build of height 64 plans with the lock rule inside its one plan launch, and it IS the build of its two
    fields named by hand: the plan equals the host mirror of the rule word for word (support/lockchk.py), y is
    within the tolerance and has the named build's bits, in calls where the rule locks and in calls where it keeps
    the production plan; there the bits are those of the q15 build without the lever."""
    from support.lockchk import lock_compare
    from test_lock_rule import _inp

    W = inputs.make_weights("lock_small", "mxfp4", seed=3)
    kw = dict(H=W.H, I=W.I, E=W.E, K=W.K, BM=64, w_dtype="fp4")
    op = make_op(W, 64, fast=True)
    named, q15 = Z.ZMoe(Z.ZMoeConfig(slab_q15=True, slab_cs=True, lock_on=True, **kw), share=op), Z.ZMoe(Z.ZMoeConfig(slab_q15=True, **kw), share=op)  # (q15: plain, no exponents)
    assert levers(op.cfg) == PRESET["fp4", 64] and dataclasses.replace(op.cfg, fast=False) == named.cfg and op.cfg.LOCK and op.plan1 is not None and not q15.cfg.LOCK
    locked = kept = 0
    for g in (None, 64, 7):  # the rule's grid (one workgroup per CU) and two of the goal matrix's grids (the rule locks more often on few ranks)
        for routing, M in (("zipf", 384), ("zipf", 1024), ("zipf", 1536), ("replay:prefill", 2048), ("uniform", 768), ("balanced", 256), ("two", 333), ("uniform", 37)):
            inp = _inp(W, routing, M)
            n0 = op.plan_ones
            y = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H), direct=False)
            r = lock_compare(op, inp.topk_ids, inp.topk_w, None, op.cfg.CUS if g is None else g)
            m = inputs.compare(y, inp.reference())
            assert not m["nan"] and m["n_bad"] == 0 and op.status() == 0 and op.plan_ones == n0 + 1, (routing, M, g, m)
            assert same(y, named(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H), direct=False)), (routing, M, g)
            assert same(y, op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H), direct=False)), (routing, M, g)
            if r["kh"] > 0:
                locked += 1
            else:
                kept += 1
                assert same(y, q15(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H), direct=False)), (routing, M, g)
    assert locked >= 1 and kept >= 2, (locked, kept)  # (1 of the 8 cases locks at the rule's grid: measured)
    assert all(b.status() == 0 and b.retries == 0 and b.wide_fallbacks == 0 for b in (op, named, q15)) and op.plan_fallbacks == 0
    del op, named, q15, W
    _free()


def test_small_calls_run_the_default_build(dsv3):
    """DeepSeek-V3: below M H > 736 CUS (the fast op's own line: M 26 and below, which
    includes M 19 - 26, where the fast build buys nothing) the fast op runs the build of fast=False: the default op's
    configuration and bits.  From M 27 on: the fast build of the call's height, and build_for() names it."""
    fast, plain, W = dsv3
    for M, routing in ((1, "replay:decode"), (4, "uniform"), (16, "replay:decode"), (18, "uniform"), (19, "uniform"), (23, "replay:decode"), (24, "uniform"), (26, "replay:decode")):
        inp = inputs.make_inputs(M, routing, W, 1)
        ya, yb = fast(inp.x, inp.topk_ids, inp.topk_w), plain(inp.x, inp.topk_ids, inp.topk_w)
        assert same(ya, yb) and fast._last.cfg == plain._last.cfg and levers(fast._last.cfg) == () and fast.build_for(M) is fast._last
    inp = inputs.make_inputs(27, "uniform", W, 1)
    y = fast(inp.x, inp.topk_ids, inp.topk_w)
    assert levers(fast._last.cfg) == OPSET["fp4", 16] and fast.build_for(27) is fast._last and fast.build(16) is fast._last
    assert fast._csw == 0 and fast.line == ZO.FAST_LINE and fast._cst is not None and fast._cst.cfg.CS and fast._cst._cap is None  # weights of one scale: the tables say so; their holder is never launched
    assert not same(y, plain(inp.x, inp.topk_ids, inp.topk_w))  # ... whose bits are not the default's
    assert goal_status(inp, y)[0] == "PASS"
    assert set(fast._ops) == {16, (16, "fp32")} and set(plain._ops) == {16} and len({id(b.w1) for b in fast._ops.values()}) == 1
    assert fast.status() == 0 and plain.status() == 0 and fast.wide_fallbacks == 0


@pytest.mark.parametrize("M,routing,seed", [(64, "replay:decode", 0), (300, "zipf", 3), (1024, "replay:prefill", 3), (2048, "replay:prefill", 4)])
def test_fast_dsv3_rule_grid(dsv3, M, routing, seed):
    """DeepSeek-V3 at the rule's grid (g = None: what a caller runs), every tile height: the goal matrix's rule, two calls
    with equal bits, and next to the default op on the same input: other last bits, nothing more."""
    fast, plain, W = dsv3
    inp = inputs.make_inputs(M, routing, W, seed)
    y = fast(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(M, W.H))
    b = fast.build_for(M)
    assert b is fast._last and levers(b.cfg) == OPSET["fp4", fast.tile_height(M)] and b.cfg.slab_half == "q15"
    st, q, nbad = goal_status(inp, y)
    assert st in ("PASS", "PASS(ties)"), (st, q, nbad)
    assert same(y, fast(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(M, W.H)))
    y0 = plain(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(M, W.H))
    assert plain._last.cfg.slab_half is None and not same(y, y0)
    assert (y.float() - y0.float()).abs().max().item() <= 2.0**-6 * y0.float().abs().max().item()
    assert fast.status() == 0 and fast.retries == 0 and fast.wide_fallbacks == 0 and plain.status() == 0
    inp._ref.clear()


def test_fast_goal_matrix_tp8(monkeypatch):
    """The goal matrix's rows of the TP8 shard (tests/kernel/goal_matrix.py run(): its ten routings, g in {1, 2, 7, 64, 255,
    256, 257}, each launch into a NaN-filled y) with the flag, by the matrix's own rule: no FAIL, every launch
    bit-equal to the first, status 0.  H 7168: every row but M 1 and M 4 runs a fast build."""
    made = []

    class Op(ZO.ZMoeOp):
        def __init__(self, *a, **kw):
            super().__init__(*a, **kw)
            made.append(self)

    monkeypatch.setattr(GM.ZO, "ZMoeOp", Op)
    rows = []
    GM.run("dsv3_tp8", "mxfp4", 2, rows, fast=True)
    assert len(rows) == 10 * len(GM.GS) and {r["M"] for r in rows} == {1, 4, 64, 200, 333, 512, 1024, 2048, 4096}
    bad = [(r["routing"], r["M"], r["g"], r["err_over_tol"], r["outside"], r["ties"], r["rep"], r["st"]) for r in rows if r["status"] not in ("PASS", "PASS(ties)")]
    assert not bad, bad
    assert all(r["rep"] == r["launches"] and r["st"][0] == 0 and r["st"][1] == 0 for r in rows)
    op = made[-1]
    assert {k: levers(b.cfg) for k, b in op._ops.items()} == {(16, "fp32"): (), **{bm: OPSET["fp4", bm] for bm in (16, 32, 64, 128)}}
    assert op.wide_fallbacks == 0
    made.clear()
    _free()
