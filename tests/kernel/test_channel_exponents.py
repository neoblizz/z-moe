"""Tests of ZMoeConfig.slab_cs, the channel exponents for the q15 partial outputs.  The field is off by default
and part of `fast`.

The 8 values of a q15 slot share one exponent, so an output channel far above its slot neighbors costs them bits.
With the flag the op makes one exponent per (expert, output channel) from the packed down weights, folds it into
its own copy of the scales, and the reducers multiply back.

    python -m pytest tests/kernel/test_channel_exponents.py
"""

import copy
import dataclasses
import gc

import pytest
import torch

from support import inputs
from zmoe.kernel import op as ZO
from zmoe.kernel import zmoe as Z
import goal_matrix as GM
from test_decode_plans import nan_y
from test_any_grid import routed, verify

pytestmark = pytest.mark.gpu

inputs.SHAPES.setdefault("dec_k8", (64, 8, 256, 512))  # E, K, H, I (tests/kernel/test_half_precision_slab.py)
S = dict(H=7168, I=2048, E=256, K=8)  # DeepSeek-V3
BUILDS = [("fp4", bm) for bm in (16, 32, 64, 128)] + [("bf16", bm) for bm in (16, 32, 64)]  # the default builds
PINS = pytest.mark.pins_default("slab_cs", "slab_q15", "fast")
DEV = "cuda"


def same(a, b):
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


def scale_rows(W, k):
    """Row (e, c) of the down projection times 2^k[e, c] (int64 [E, H]), exact: the E8M0 bytes of the packed row and the
    bf16 values the reference reads (bench/inputs.py Weights)."""
    s = W.w2_s.view(W.E, W.H, W.I // 32)
    new = s.to(torch.int16) + k[:, :, None].to(torch.int16)
    assert int(new.min()) >= 1 and int(new.max()) <= 254
    s.copy_(new.to(torch.uint8))
    W.W2 *= torch.ldexp(torch.ones(k.shape, dtype=torch.float32, device=k.device), k.to(torch.int32))[:, :, None].to(W.W2.dtype)


def scaled_copy(W, k):
    """A Weights that shares everything with W but the down projection, which is W's with its rows scaled (scale_rows)."""
    V = copy.copy(W)
    V.W2, V.w2_s = W.W2.clone(), W.w2_s.clone()
    scale_rows(V, k)
    return V


def zero_expert(W, e, byte=None):
    """Expert e of the down projection without energy: every fp4 code 0, and 0 in the bf16 values the reference reads;
    byte: also every E8M0 scale byte of its rows.  (W.w2_q, W.w2_s, W.W2 are W's own tensors after this.)"""
    W.w2_q, W.w2_s, W.W2 = W.w2_q.clone(), W.w2_s.clone(), W.W2.clone()
    W.w2_q[e * W.H : (e + 1) * W.H] = 0
    W.W2[e] = 0
    if byte is not None:
        W.w2_s[e * W.H : (e + 1) * W.H] = byte


def slot_of(H, c):
    """The 8 channels of the q15 slot that holds channel c (in the slot's order)."""
    g = Z.cs_slots(torch.arange(H)[None])[0]
    return g[(g == c).any(1)][0].tolist()


def folded_scales(W, s):
    """The packed W2 scales of W with s[e, c] subtracted from every E8M0 byte of row (e, c), in the kernel's layout: plain
    q15 on them makes the slab that q15 with the flag makes on W (2^-s x the partial, exactly)."""
    b = (W.w2_s.view(W.E, W.H, W.I // 32).to(torch.int16) - s[:, :, None].to(torch.int16)).to(torch.uint8).view(W.E * W.H, W.I // 32)
    return inputs.e8m0_shuffle(b).view(torch.uint8).contiguous()


def unshuffle(cfg, s2):
    """The kernel's layout of the W2 scales -> [E, H, I / 32] (the inverse of e8m0_shuffle)."""
    return Z.cs_scales(cfg, s2).permute(0, 1, 6, 4, 2, 5, 3).reshape(cfg.E, cfg.H, cfg.SCK2 * 8)[:, :, : cfg.I // 32]


def tables(buf, E, H):
    """The op's tables (Z.cs_tables) -> (the header's word, the layer's factors [H / 8, 8], the experts' own [E, H / 8, 8])."""
    t = buf[Z.CS_HDR :].view(torch.float32)
    return int(buf[:4].view(torch.int32)[0]), t[:H].view(H // 8, 8), t[H:].view(E, H // 8, 8)


def window(n2, s):
    """The rule's promise: in every slot the largest scaled row is at most 2^CS_WIN times the smallest level of its
    rows that are not zero, level = max(row norm, the expert's median row norm) / 2^s.  -> the largest ratio found."""
    pos = n2 > 0
    srt = torch.where(pos, n2, torch.full_like(n2, float("inf"))).sort(dim=1).values
    med2 = srt.gather(1, ((pos.sum(1) - 1).clamp(min=0) // 2)[:, None])[:, 0]
    g, sg = Z.cs_slots(n2), Z.cs_slots(s)
    lim = torch.where(g > 0, torch.ldexp(torch.maximum(g, med2[:, None, None]), -2 * sg), torch.full_like(g, float("inf"))).amin(2)
    top = torch.ldexp(g, -2 * sg).amax(2)
    assert bool(((top <= lim * 4.0**Z.CS_WIN) | (top == 0)).all())
    return float((top / lim)[top > 0].max().sqrt())


def goal_status(inp, y):
    """The rule of tests/kernel/goal_matrix.py for one output: PASS, PASS(ties) (every element outside the tolerance explained
    as a bf16 rounding tie of h, by its own explain_ties and limit), else FAIL; and the elements outside."""
    ref = inp.reference()
    _, nbad, nan, _ = GM.measure(y, ref)
    if nan:
        return "FAIL", nbad
    if nbad == 0:
        return "PASS", nbad
    adj, _, _, far, failed = GM.explain_ties(inp, y, ref)
    return ("PASS(ties)" if GM.measure(y, adj)[1] == 0 and not failed and far <= GM.FAR else "FAIL"), nbad


def _free():
    gc.collect()
    torch.cuda.empty_cache()


def _forget(*Ws):
    import test_any_grid as m2

    ids = {id(w) for w in Ws}
    for k in [k for k in m2._CACHE if k[0] in ids]:
        del m2._CACHE[k]


def mk(W, pk, bm=16, **kw):
    return Z.ZMoe(Z.ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=bm, w_dtype="fp4", **kw), packed=pk)


# ------------------------------------------------------------------------------------------- no launch
@PINS
def test_flag_off_is_the_default_configuration():
    d = {f.name: f.default for f in dataclasses.fields(Z.ZMoeConfig)}
    assert d["slab_cs"] is False and "slab_cs" not in Z.TAG_VALUES
    for dt, bm in BUILDS:
        kw = dict(S, BM=bm, w_dtype=dt)
        a, b = Z.ZMoeConfig(**kw), Z.ZMoeConfig(slab_cs=False, **kw)
        assert a == b and hash(a) == hash(b) and a.slab_cs is False and a.CS is False
        assert Z.ZMoeConfig(**kw, **Z.TAG_VALUES) == Z.ZMoeConfig(slab_cs=False, **kw, **Z.TAG_VALUES)
        on = Z.ZMoeConfig(slab_cs=True, **kw)  # the flag without q15: nothing but the field differs, no build reads it
        assert on.CS is False and dataclasses.replace(on, slab_cs=False) == a and on.slab_half is None and on.frontier is a.frontier
        q, qc = Z.ZMoeConfig(slab_q15=True, **kw), Z.ZMoeConfig(slab_q15=True, slab_cs=True, **kw)
        assert q.CS is False and qc.CS is (dt == "fp4") and dataclasses.replace(qc, slab_cs=False) == q  # bf16 weights: not built, nothing changes
        f = Z.ZMoeConfig(fast=True, **kw)  # the preset has the flag wherever it has the q15 format 
        assert f.slab_cs is (dt == "fp4") and f.CS is (dt == "fp4") and f.slab_q15 is (dt == "fp4")
        assert Z.ZMoeConfig(fast=True, slab_cs=True, **kw).CS is (dt == "fp4")
        off = Z.ZMoeConfig(fast=True, slab_cs=False, **kw)  # a named field wins: the fast build of the tag zmoe-r14 (q15 without the exponents)
        assert off.slab_cs is False and off.CS is False and off.slab_q15 is (dt == "fp4") and dataclasses.replace(f, slab_cs=False) == off
        nq = Z.ZMoeConfig(fast=True, slab_q15=False, **kw)  # the format named off: the exponents go with it
        assert nq.slab_cs is False and nq.CS is False and Z.ZMoeConfig(fast=True, slab_q15=True, **kw).CS is (dt == "fp4")
        for v in (2, 3):  # the measurement values next to the flag: the caller's
            assert Z.ZMoeConfig(fast=True, slab_cs=v, **kw).slab_cs == v and Z.ZMoeConfig(fast=True, slab_cs=v, **kw).CS is (dt == "fp4")
        kt = Z.ZMoeConfig(fast=True, ktime=True, **kw)  # a stamp build of the fast variant: q15 without the exponents (the debug buffer's argument)
        assert kt.slab_cs is False and kt.CS is False and kt.slab_q15 is (dt == "fp4")
    op = ZO.ZMoeOp(w_dtype="fp4", slab_cs=True, **S)  # an op with the flag alone: no packed slab, one build per height
    assert not op.twin and not op.packed_slab and not any(op.packs(M) for M in (1, 19, 4096))
    oq = ZO.ZMoeOp(w_dtype="fp4", slab_q15=True, slab_cs=True, **S)  # with q15: the q15 builds from M 19 on, the fp32 twin below
    assert oq.twin and [oq._key(M, oq.tile_height(M)) for M in (18, 19, 1024)] == [(16, "fp32"), 16, 64]
    assert Z.ZMoeConfig(BM=64, **oq.kw).CS and not dataclasses.replace(Z.ZMoeConfig(BM=16, **oq.kw), **{f: False for f in ZO.SLAB_FLAGS}).CS
    with pytest.raises(AssertionError, match="slab_cs"):  # the tables' address rides in the debug buffer's argument
        Z.ZMoeConfig(BM=16, w_dtype="fp4", slab_q15=True, slab_cs=True, ktime=True, **S)
    assert not Z.ZMoeConfig(BM=16, w_dtype="fp4", slab_cs=True, ktime=True, **S).CS
    for v in (2, 3):  # the measurement values: the same build (the header is data), another header
        assert Z.ZMoeConfig(BM=64, w_dtype="fp4", slab_q15=True, slab_cs=v, **S).CS and not Z.ZMoeConfig(BM=64, w_dtype="fp4", slab_cs=v, **S).CS
    with pytest.raises(AssertionError, match="slab_cs"):
        Z.ZMoeConfig(BM=16, w_dtype="fp4", slab_cs=4, **S)


def test_table_rule():
    """cs_exponents on given norms (squared): a row more than 8 x above its slot's smallest level goes down into 4 - 8 x
    of it; the layer's exponent of a channel is the largest over the experts; an expert that does not follow gets the
    remainder; rows of one scale, rows below the median, zero rows and slots that are large as a whole keep 0."""
    E, H = 6, 64
    one = torch.ones((E, H), dtype=torch.float64)
    s, sl = Z.cs_exponents(one)
    assert int(s.abs().sum()) == 0 and int(sl.abs().sum()) == 0 and s.dtype == torch.int32
    assert torch.equal(Z.cs_channels(Z.cs_slots(torch.arange(2 * H).view(2, H))), torch.arange(2 * H).view(2, H))
    assert slot_of(H, 37) == [36, 37, 38, 39, 52, 53, 54, 55] and slot_of(H, 16) == [0, 1, 2, 3, 16, 17, 18, 19]
    n = one.clone()
    n[:, 37] = 4.0**6  # 64 x in every expert: down to 8 x (the window's edge is inside)
    n[:, 5] = 64.0  # exactly 8 x: nothing
    n[:, 9] = 64.5  # just above: one step
    n[:, 21] = 4.0**-3  # a row below the median: nothing, and not what its slot is measured against
    n[:, 22] = 0.0  # a zero row
    n[:, 40:44] = n[:, 56:60] = 4.0**5  # a slot that is 32 x as a whole
    s, sl = Z.cs_exponents(n)
    want = torch.zeros(H, dtype=torch.int32)
    want[37], want[9] = 3, 1
    assert torch.equal(sl, want) and torch.equal(s, want[None].expand(E, H)) and window(n, s) == 8.0
    for k in range(1, 12):  # 2^k in every expert: the layer's exponent, no expert has factors of its own
        m = one.clone() * (1 + 0.02 * torch.rand((E, H), dtype=torch.float64, generator=torch.Generator().manual_seed(k))) ** 2
        m[:, 37] *= 4.0**k
        s, sl = Z.cs_exponents(m)
        assert int(sl[37]) in (max(0, k - 3), max(0, k - 2)) and int((sl != 0).sum()) == (k >= 3) and torch.equal(s, sl[None].expand(E, H)), k
        assert 1.0 <= window(m, s) <= 8.0
    n = one.clone()
    n[1::2, 37] = 4.0**10  # 1024 x in every second expert: the layer's exponent is theirs ..
    n[0, 3] = 1e-12  # (a tiny row in one expert: nothing)
    s, sl = Z.cs_exponents(n)
    assert int(sl[37]) == 7 and int((sl != 0).sum()) == 1 and bool((s[:, 37] == 7).all()) and int(s[1::2].sum()) == 7 * (E // 2)
    oth = [c for c in slot_of(H, 37) if c != 37]
    assert bool((s[0::2][:, oth] == 4).all()) and int(s[0::2].sum()) == (7 + 4 * 7) * (E // 2)  # .. and the others' slot follows it down: factors of their own
    assert window(n, s) == 8.0
    n = one.clone()
    n[2, 37] = 4.0**20  # beyond the largest exponent: cut
    s, sl = Z.cs_exponents(n)
    assert int(s.max()) <= Z.CS_SMAX and int(sl[37]) == 17


def test_table_from_packed_equals_table_from_originals():
    """The op is given packed MXFP4 weights only.  Its tables (cs_tables: row norms from the codes and the E8M0 bytes) are
    the tables made from the weights those tensors hold (W2 [E, H, I], what an op with unpacked weights is given), on
    weights with rows of many scales, a zero row and a zero scale block; the factors are 2^sl, 2^(s - sl) and 2^-s in
    the slot's order; the caller's tensors are not written."""
    W = inputs.make_weights("dec_k8", "mxfp4", seed=3)
    E, H, I = W.E, W.H, W.I  # noqa: E741
    g = torch.Generator(device="cpu").manual_seed(11)
    k = torch.zeros((E, H), dtype=torch.int64)
    k[torch.rand((E, H), generator=g) < 0.03] = 4
    k[torch.rand((E, H), generator=g) < 0.02] = -3
    k[:, 100] = 6
    k[1::2, 200] = 10
    k[5, 7] = 25
    scale_rows(W, k.to(DEV))
    W.w2_q[3 * H + 9] = 0  # a zero row (expert 3, channel 9) ..
    W.W2[3, 9] = 0
    W.w2_q[4 * H + 10, :16] = 0  # .. and a zero scale block
    W.W2[4, 10, :32] = 0
    pk = inputs.preshuffle_mxfp4(W)
    keep = [t.clone() for t in pk]
    cfg = Z.ZMoeConfig(H=H, I=I, E=E, K=W.K, BM=16, w_dtype="fp4", slab_q15=True, slab_cs=True)
    n2, low = Z.cs_norms(cfg, pk[2], pk[3])
    n2o = W.W2.double().pow(2).sum(-1)  # the originals
    assert torch.equal(n2, n2o), float((n2 - n2o).abs().max())
    s, sl, buf, fold = Z.cs_tables(cfg, pk[2], pk[3])
    so, slo = Z.cs_exponents(n2o)
    assert torch.equal(s, so) and torch.equal(sl, slo) and bool((s >= sl[None]).all())
    assert int(s.max()) >= 20 and int((s > 0).sum()) > 300 and int((s != sl[None]).sum()) > 100 and int(s[3, 9]) == int(sl[9]) and 1.0 <= window(n2, s) <= 8.0
    assert all(torch.equal(a, b) for a, b in zip(pk, keep))
    nb = E * cfg.s2_bytes
    assert buf.numel() == cfg.cs_bytes == Z.CS_HDR + 4 * H + 4 * E * H and buf.dtype == torch.uint8 and fold.numel() == nb and fold.dtype == torch.uint8
    old, new = unshuffle(cfg, pk[3]).to(torch.int32), unshuffle(cfg, fold).to(torch.int32)
    assert torch.equal(new, torch.where(old > 0, old - s[:, :, None], old)) and int(new[old > 0].min()) >= Z.CS_FLOOR
    assert torch.equal(fold, folded_scales(W, s).reshape(-1)[:nb])
    one = lambda x: torch.ldexp(torch.ones(x.shape, device=DEV), x)  # noqa: E731
    hdr, tl, tr = tables(buf, E, H)
    assert hdr == 3 and not bool(buf[4 : Z.CS_HDR].any())
    assert torch.equal(tl, one(Z.cs_slots(sl[None])[0])) and torch.equal(tr, one(Z.cs_slots(s - sl[None])))
    # the floor: rows whose scale bytes are small keep an exponent that leaves every folded byte at CS_FLOOR or above
    scale_rows(W, torch.full((E, H), -88, dtype=torch.int64, device=DEV))
    pk2 = inputs.preshuffle_mxfp4(W)
    s2, sl2, buf2, fold2 = Z.cs_tables(cfg, pk2[2], pk2[3])
    old2, new2 = unshuffle(cfg, pk2[3]).to(torch.int32), unshuffle(cfg, fold2).to(torch.int32)
    low2 = torch.where(old2 > 0, old2, torch.full_like(old2, 255)).amin(2)
    assert torch.equal(sl2, sl) and torch.equal(s2, torch.minimum(s, (low2 - Z.CS_FLOOR).clamp(0, Z.CS_SMAX))) and int((s2 < s).sum()) > 0
    assert torch.equal(new2, torch.where(old2 > 0, old2 - s2[:, :, None], old2)) and int(new2[old2 > 0].min()) >= min(Z.CS_FLOOR, int(old2[old2 > 0].min()))
    assert torch.equal(tables(buf2, E, H)[2], one(Z.cs_slots(s2 - sl2[None])))  # (a cut exponent: a factor below 1)
    del W, pk, pk2, keep
    _free()


def test_zero_expert_keeps_the_header():
    """A row without energy needs no factor.  An all-zero expert whose scale bytes
    are below the floor has its exponents cut to 0, away from the layer's; it makes partials of 0 whatever the factor,
    so the header keeps the word it has without that expert (2: the layer's loop) and all E experts stay off the
    per-route loop.  Scale bytes of 0 (what the tree's quantizer writes for an empty block), 1, the floor's edge, and
    the bytes the rows had.  A row WITH energy whose exponent is cut still sets the bit."""
    W = inputs.make_weights("dec_k8", "mxfp4", seed=4)
    E, H = W.E, W.H
    k = torch.zeros((E, H), dtype=torch.int64, device=DEV)
    k[:, 100] = 6
    scale_rows(W, k)
    cfg = Z.ZMoeConfig(H=H, I=W.I, E=E, K=W.K, BM=16, w_dtype="fp4", slab_q15=True, slab_cs=True)
    pk = inputs.preshuffle_mxfp4(W)
    s0, sl0, buf0, fold0 = Z.cs_tables(cfg, pk[2], pk[3])
    assert tables(buf0, E, H)[0] == 2 and int(sl0[100]) in (3, 4) and int((sl0 != 0).sum()) == 1 and torch.equal(s0, sl0[None].expand(E, H))
    oth = torch.arange(E, device=DEV) != 5
    for byte in (0, 1, Z.CS_FLOOR - 1, Z.CS_FLOOR + 1, None):
        V = copy.copy(W)
        zero_expert(V, 5, byte)
        pv = inputs.preshuffle_mxfp4(V)
        n2, low = Z.cs_norms(cfg, pv[2], pv[3])
        s, sl, buf, fold = Z.cs_tables(cfg, pv[2], pv[3])
        hdr, tl, tr = tables(buf, E, H)
        assert int((n2[5] != 0).sum()) == 0 and bool((n2[oth] > 0).all())
        assert hdr == 2, byte  # the word it has without that expert
        assert torch.equal(sl, sl0) and torch.equal(s[oth], s0[oth]) and torch.equal(tl, tables(buf0, E, H)[1]) and bool((tr[oth] == 1).all())
        cut = byte is not None and 0 < byte < Z.CS_FLOOR + int(sl0[100])  # (bytes of 0 are no scale: never folded, nothing is cut)
        assert int(s[5, 100]) == ((max(byte - Z.CS_FLOOR, 0) if cut else int(sl0[100]))), (byte, int(s[5, 100]))
        assert bool((tr[5] != 1).any()) == cut  # its table row keeps the factor that fits its bytes: no reducer reads it for a partial that is not 0
        old, new = unshuffle(cfg, pv[3]).to(torch.int32), unshuffle(cfg, fold).to(torch.int32)
        assert torch.equal(new, torch.where(old > 0, old - s[:, :, None], old))
        assert not byte or (bool((new[5] >= min(byte, Z.CS_FLOOR)).all()) and int(new[5].max()) == byte)  # (its bytes: no lower than the floor, or as given)
        del V, pv
    # A row WITH energy whose exponent is cut still counts: expert 7 as it is, every scale byte lower by the same step
    # (its rows keep their proportions and follow the layer), so that the lowest byte of row 100 is one above the floor.
    V = scaled_copy(W, torch.zeros((E, H), dtype=torch.int64, device=DEV))
    b = V.w2_s.view(E, H, W.I // 32)
    b7 = b[7].to(torch.int16) - (int(b[7, 100].min()) - (Z.CS_FLOOR + 1))
    assert int(b7.min()) >= 1
    b[7] = b7.to(torch.uint8)
    pv = inputs.preshuffle_mxfp4(V)
    n2, _ = Z.cs_norms(cfg, pv[2], pv[3])
    s, sl, buf, fold = Z.cs_tables(cfg, pv[2], pv[3])
    assert bool((n2[7] > 0).all()) and torch.equal(sl, sl0) and int(s[7, 100]) == 1 < int(sl[100]) and int((s[7] != 0).sum()) == 1
    assert torch.equal(s[torch.arange(E, device=DEV) != 7], s0[torch.arange(E, device=DEV) != 7]) and tables(buf, E, H)[0] == 3
    del W, V, pk, pv
    _free()


# ------------------------------------------------------------------------------------------- launches: a small shape
@pytest.fixture(scope="module")
def small():
    """dec_k8, MXFP4, tile height 16: plain q15 and q15 with the flag on ONE set of packed tensors (weights of one scale)."""
    W = inputs.make_weights("dec_k8", "mxfp4", seed=1)
    pk = inputs.preshuffle_mxfp4(W)
    q, c = mk(W, pk, slab_q15=True), mk(W, pk, slab_q15=True, slab_cs=True)
    yield q, c, W, pk
    _forget(W)
    del q, c, W, pk
    _free()


@PINS
def test_flag_without_q15_same_bits():
    """ZMoeOp(slab_cs=True) is ZMoeOp(): no table is made, the same configuration but for the field, the same bits; a
    q15 op that names the flag off is the q15 op; an op on bf16 weights that names the flag builds and runs as without."""
    W = inputs.make_weights("dec_k8", "mxfp4", seed=1)
    kw = dict(H=W.H, I=W.I, E=W.E, K=W.K, w_dtype="fp4", packed=inputs.preshuffle_mxfp4(W))
    a, b = ZO.ZMoeOp(**kw), ZO.ZMoeOp(slab_cs=True, **kw)
    qa, qb = ZO.ZMoeOp(slab_q15=True, **kw), ZO.ZMoeOp(slab_q15=True, slab_cs=False, **kw)
    for routing, M, g in (("uniform", 5, None), ("uniform", 40, None), ("zipf", 300, 256), ("uniform", 700, None)):
        inp = routed(W, routing, M, 1)
        ya, yb = (o(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H)) for o in (a, b))
        assert same(ya, yb) and dataclasses.replace(b._last.cfg, slab_cs=False) == a._last.cfg and not b._last.cfg.CS
        assert b._last.cst is None and b._last._wptr == a._last._wptr and "cs" not in b.buffer_bytes()
        yq, yr = (o(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H)) for o in (qa, qb))
        assert same(yq, yr) and qa._last.cfg == qb._last.cfg
    assert a.status() == 0 and b.status() == 0 and qa.status() == 0 and qb.status() == 0
    _forget(W)
    del a, b, qa, qb, kw
    Wb = inputs.make_weights("dec_k8", "bf16", seed=1)
    kb = dict(H=Wb.H, I=Wb.I, E=Wb.E, K=Wb.K, Wg=Wb.Wg, Wu=Wb.Wu, W2=Wb.W2)
    p, c = ZO.ZMoeOp(slab_q15=True, **kb), ZO.ZMoeOp(slab_q15=True, slab_cs=True, **kb)
    inp = routed(Wb, "uniform", 40, 1)  # an op that names the flag on bf16 weights builds and runs: the flag is not read
    yp, yc = (o(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(40, Wb.H)) for o in (p, c))
    assert same(yp, yc) and not c._last.cfg.CS and c._last.cst is None and dataclasses.replace(c._last.cfg, slab_cs=False) == p._last.cfg
    assert not Z.ZMoeConfig(BM=16, **c.kw).CS and Z.ZMoeConfig(BM=16, **c.kw).slab_half == "q15" and p.status() == 0 and c.status() == 0
    _forget(Wb)
    del p, c, Wb, kb
    _free()


@pytest.mark.parametrize("g", GM.GS + [None])
def test_zero_exponents_small(small, g):
    """Weights of one scale: every exponent is 0, every factor is 1, the op reads the caller's scales (no copy) and the
    output has the bits of plain q15: direct plan and sorter plan, the goal matrix's grids and the rule's."""
    q, c, W, pk = small
    assert c.cfg.CS and not q.cfg.CS and int(c.cs_exp.abs().sum()) == 0 and int(c.cs_layer.abs().sum()) == 0
    assert c.s2c is None and c._wptr == q._wptr and c._wptr[3] == pk[3].data_ptr() and c.cst.numel() == c.cfg.cs_bytes
    hdr, tl, tr = tables(c.cst, W.E, W.H)
    assert hdr == 0 and bool((tl == 1).all()) and bool((tr == 1).all())
    for routing, M in (("uniform", 1), ("uniform", 5), ("zipf", 16), ("one-expert", 7), ("uniform", 40), ("uniform", 200), ("uniform", 300), ("zipf", 600)):
        inp = routed(W, routing, M, 1)
        for direct in (True, False) if c.cfg.direct_ok(M) else (False,):
            yq, yc = (o(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H), direct=direct) for o in (q, c))
            assert same(yq, yc), (routing, M, direct)
        verify(c, inp, yc)
    assert c.status() == 0 and c.retries == 0 and c.fallbacks == 0 and c.wide_fallbacks == 0


@pytest.fixture(scope="module")
def small_x():
    """dec_k8 with channel 100 scaled by 2^7 in every expert (the layer's exponent) and channel 37 by 2^10 in every
    second expert (the others get factors of their own): q15 with the flag, plain q15 on the same weights with the
    op's exponents FOLDED into their scales, the fp32 op."""
    W = inputs.make_weights("dec_k8", "mxfp4", seed=2)
    k = torch.zeros((W.E, W.H), dtype=torch.int64, device=DEV)
    k[:, 100] = 7
    k[1::2, 37] = 10
    scale_rows(W, k)
    pk = inputs.preshuffle_mxfp4(W)
    c, wide = mk(W, pk, slab_q15=True, slab_cs=True), mk(W, pk)
    f = mk(W, (pk[0], pk[1], pk[2], folded_scales(W, c.cs_exp)), slab_q15=True)
    yield c, f, wide, W, pk
    _forget(W)
    del c, f, wide, W, pk
    _free()


@pytest.mark.parametrize("g", [1, 7, 256, 257, None])
def test_scaled_small(small_x, g):
    """Scaled channels, to the bit: the flag's output = plain q15 on the folded weights (the same slab), every column
    times its layer factor, but for the slot whose exponents differ from expert to expert; every call within the
    tolerance of the fp32 build's check; both plans.  (The reducers' path of small shares, the header's word 3: the
    experts' own factors per route, then the layer's.)"""
    c, f, wide, W, pk = small_x
    s, sl = c.cs_exp, c.cs_layer
    hdr, tl, tr = tables(c.cst, W.E, W.H)
    own = slot_of(W.H, 37)
    assert int(sl[100]) in (4, 5) and int(sl[37]) in (7, 8) and int((sl != 0).sum()) == 2 and bool((s[:, 100] == sl[100]).all())
    assert hdr == 3 and bool((s[1::2] == sl[None]).all()) and bool((s[0::2][:, [j for j in own if j != 37]] >= 3).all())
    assert int((s != sl[None]).any(0).sum()) == 7 and bool((tr != 1).any()) and torch.equal(tl, torch.ldexp(torch.ones((W.H // 8, 8), device=DEV), Z.cs_slots(sl[None])[0]))
    assert c._wptr[3] == c.s2c.data_ptr() != pk[3].data_ptr() and torch.equal(c.s2c, folded_scales(W, s).reshape(-1)[: c.s2c.numel()])
    fac = torch.ldexp(torch.ones(W.H, device=DEV), sl)
    cols = torch.ones(W.H, dtype=torch.bool, device=DEV)
    cols[own] = False
    for routing, M in (("uniform", 1), ("zipf", 16), ("uniform", 40), ("uniform", 200), ("uniform", 300), ("zipf", 600)):
        inp = routed(W, routing, M, 1)
        for direct in (True, False) if c.cfg.direct_ok(M) else (False,):
            yc, yf = (o(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H), direct=direct) for o in (c, f))
            assert torch.equal(yc.float()[:, cols], (yf.float() * fac)[:, cols]), (routing, M, direct)
            assert not same(yc, yf)
            verify(c, inp, yc)
            assert same(yc, c(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H), direct=direct))
    # under an expert mask (the factors are indexed by the GLOBAL expert id, as the weights): the same, and the masked formula
    mask = torch.ones(W.E, dtype=torch.int32, device=DEV)
    mask[::3] = 0
    for routing, M in (("uniform", 40), ("zipf", 600)):
        inp = routed(W, routing, M, 1)
        rin = inputs.MoEInputs(W, M, inp.routing, inp.seed, inp.x, inp.topk_ids, inp.topk_w * mask[inp.topk_ids.long()].float())
        for direct in (True, False) if c.cfg.direct_ok(M) else (False,):
            yc, yf = (o(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H), direct=direct, expert_mask=mask) for o in (c, f))
            assert torch.equal(yc.float()[:, cols], (yf.float() * fac)[:, cols]), (routing, M, direct)
            verify(c, rin, yc)
    assert c.status() == 0 and c.retries == 0 and c.wide_fallbacks == 0


def test_fp32_fallback_reads_the_unfolded_scales(small_x):
    """A call whose sums are not finite (one token row of x at 1e30) is recomputed with fp32 partials: that build reads the
    caller's scales, not the folded copy: the fp32 op's bits in every other row."""
    c, f, wide, W, pk = small_x
    inp = copy.copy(routed(W, "uniform", 300, 1))
    x = inp.x.float()
    x[7] *= 1e30
    inp.x = x.to(torch.bfloat16).contiguous()
    n = c.wide_fallbacks
    ya = c(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(300, W.H))
    yb = wide(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(300, W.H))
    rows = torch.arange(300, device=DEV) != 7
    assert c.wide_fallbacks == n + 1 and c.status() == 0 and same(ya[rows], yb[rows])
    assert not torch.isfinite(ya[7].float()).all() and not torch.isfinite(yb[7].float()).all()
    assert torch.isfinite(ya[rows].float()).all() and bool((ya[rows][:, 100].float() != 0).any())
    assert not c._wide.cfg.CS and c._wide.cst is None and c._wide._wptr[3] == pk[3].data_ptr() != c._wptr[3]
    ok = routed(W, "uniform", 300, 1)  # in range again: no fallback, the flag's build
    verify(c, ok, c(ok.x, ok.topk_ids, ok.topk_w, y=nan_y(300, W.H)))
    assert c.wide_fallbacks == n + 1


@pytest.fixture(scope="module")
def small_z():
    """dec_k8 with channel 100 scaled by 2^6 in every expert (the layer's exponent) and expert 5 ALL ZERO with scale bytes
    of 1 (below the floor: its exponents are cut to 0): q15 with the flag, and plain q15 on the same weights with the
    op's exponents folded into their scales."""
    W = inputs.make_weights("dec_k8", "mxfp4", seed=4)
    k = torch.zeros((W.E, W.H), dtype=torch.int64, device=DEV)
    k[:, 100] = 6
    scale_rows(W, k)
    zero_expert(W, 5, 1)
    pk = inputs.preshuffle_mxfp4(W)
    c = mk(W, pk, slab_q15=True, slab_cs=True)
    f = mk(W, (pk[0], pk[1], pk[2], folded_scales(W, c.cs_exp)), slab_q15=True)
    yield c, f, W, pk
    _forget(W)
    del c, f, W, pk
    _free()


@pytest.mark.parametrize("g", [7, 256, None])
def test_zero_expert_small(small_z, g):
    """A zero expert whose scale bytes cannot take the layer's exponent: the header's
    word is 2, as without it, so every reducer runs the LAYER's loop (here: of the path of small shares) and none the
    per-route loop; the output is right, and to the bit plain q15's on the folded weights, every column times 2^sl."""
    c, f, W, pk = small_z
    s, sl = c.cs_exp, c.cs_layer
    hdr, tl, tr = tables(c.cst, W.E, W.H)
    oth = torch.arange(W.E, device=DEV) != 5
    assert hdr == 2 and int(sl[100]) in (3, 4) and int((sl != 0).sum()) == 1 and bool((s[oth] == sl[None]).all())
    assert int(s[5].abs().sum()) == 0 and bool((tr[5] != 1).any()) and bool((tr[oth] == 1).all())  # (its cut exponents: in the table, not in the header)
    assert c.s2c is not None and c._wptr[3] == c.s2c.data_ptr() and torch.equal(c.s2c, folded_scales(W, s).reshape(-1)[: c.s2c.numel()])
    fac = torch.ldexp(torch.ones(W.H, device=DEV), sl)
    for routing, M in (("uniform", 1), ("zipf", 16), ("uniform", 40), ("uniform", 300), ("zipf", 600)):
        inp = routed(W, routing, M, 1)
        assert (routing, M) != ("uniform", 300) or bool((inp.topk_ids == 5).any())  # the zero expert has routes
        for direct in (True, False) if c.cfg.direct_ok(M) else (False,):
            yc, yf = (o(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H), direct=direct) for o in (c, f))
            assert torch.equal(yc.float(), yf.float() * fac), (routing, M, direct)
            assert not same(yc, yf)
            verify(c, inp, yc)
    assert c.status() == 0 and c.retries == 0 and c.fallbacks == 0 and c.wide_fallbacks == 0


@pytest.fixture(scope="module")
def small_big():
    """dec_k8 with channel 37 scaled by 2^20 and channel 200 by 2^33 in every second expert: the layer's exponents are
    theirs (17 - 18, and 30: the cap), and in the other experts the two slots follow them down with factors of their own
    up to 2^27 - 2^28: q15 with the flag, and plain q15 on the same weights with the op's exponents folded in."""
    W = inputs.make_weights("dec_k8", "mxfp4", seed=5)
    k = torch.zeros((W.E, W.H), dtype=torch.int64, device=DEV)
    k[1::2, 37], k[1::2, 200] = 20, 33
    scale_rows(W, k)
    pk = inputs.preshuffle_mxfp4(W)
    c = mk(W, pk, slab_q15=True, slab_cs=True)
    f = mk(W, (pk[0], pk[1], pk[2], folded_scales(W, c.cs_exp)), slab_q15=True)
    yield c, f, W, pk
    _forget(W)
    del c, f, W, pk
    _free()


@pytest.mark.parametrize("g", [7, 256, None])
def test_large_own_exponents_small(small_big, g):
    """An expert's own exponent up to the cap.  A slot beyond a route's writers loads
    as 0 with the scale -2^116; the factor 2^own times that scale was infinite from own = 12 on (16 with a routing
    weight of 1 / 16) and 0 x inf a NaN: the range check then recomputed the call with fp32 partials (status 8).  The
    integer is multiplied first now: no NaN, no status, no recompute; within the tolerance; and to the bit plain q15's
    output on the folded weights, every column times 2^sl, but for the two slots whose exponents differ by expert."""
    c, f, W, pk = small_big
    s, sl = c.cs_exp, c.cs_layer
    own = slot_of(W.H, 37) + slot_of(W.H, 200)
    assert tables(c.cst, W.E, W.H)[0] == 3 and int(sl[37]) in (17, 18) and int(sl[200]) == Z.CS_SMAX and int((sl != 0).sum()) == 2
    assert int((s - sl[None]).max()) in (27, 28) and int(s.max()) == Z.CS_SMAX and int((s != sl[None]).any(0).sum()) == 14
    fac = torch.ldexp(torch.ones(W.H, device=DEV), sl)
    cols = torch.ones(W.H, dtype=torch.bool, device=DEV)
    cols[own] = False
    for routing, M in (("uniform", 1), ("zipf", 16), ("uniform", 40), ("uniform", 300), ("zipf", 600)):
        inp = routed(W, routing, M, 1)
        for direct in (True, False) if c.cfg.direct_ok(M) else (False,):
            n = c.wide_fallbacks
            yc, yf = (o(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H), direct=direct) for o in (c, f))
            assert c.wide_fallbacks == n and c.status() == 0, (routing, M, direct)  # no fp32 recompute, no status
            assert bool(torch.isfinite(yc.float()).all()) and torch.equal(yc.float()[:, cols], (yf.float() * fac)[:, cols]), (routing, M, direct)
            assert not same(yc, yf)
            verify(c, inp, yc)
            assert same(yc, c(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H), direct=direct))
    assert c.status() == 0 and c.retries == 0 and c.fallbacks == 0 and c.wide_fallbacks == 0


def test_weights_changed_in_place():
    """The op follows the packed W2 it was given.  The exponents, the tables and the
    folded copy of the scales are made from the caller's tensors; when the caller writes OTHER scales into the same
    tensors, the next launch sees their version counter and makes them again: the output is right (before: 512 of 512
    elements of a column outside, err / tol 7,482, where the default and plain q15 were right).  Two builds that share
    the tables (as the op's builds of several tile heights): made once, each takes the pointers at its own next launch.
    A write that torch does not count (through `.data`) is not seen: ZMoeOp.cs_remake()."""
    W = inputs.make_weights("dec_k8", "mxfp4", seed=6)
    E, H = W.E, W.H
    k = torch.zeros((E, H), dtype=torch.int64, device=DEV)
    k[:, 100] = 6
    V = scaled_copy(W, k)  # what the tensors hold first: channel 100 x 64 in every expert
    k[:, 100], k[1::2, 37] = 0, 10
    U = scaled_copy(W, k)  # .. and last: channel 37 x 1024 in every second expert (W itself: one scale)
    pk = inputs.preshuffle_mxfp4(V)  # the caller's tensors: every op below holds THESE
    c = mk(V, pk, slab_q15=True, slab_cs=True)
    c2 = Z.ZMoe(c.cfg, share=c)  # a second build on the same weights: it shares the tables
    q, d = mk(V, pk, slab_q15=True), mk(V, pk)
    inp = routed(W, "uniform", 300, 1)
    rin = lambda X: inputs.MoEInputs(X, 300, inp.routing, inp.seed, inp.x, inp.topk_ids, inp.topk_w)  # noqa: E731  (the same call, the reference of the weights X)
    run = lambda o: o(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(300, H))  # noqa: E731
    iV, iW, iU = rin(V), rin(W), rin(U)
    for o in (c, c2, d):  # (not plain q15: on V its channel 100 costs the slot neighbors bits: test_layer_exponents_dsv3)
        verify(o, iV, run(o))
    tab = c.cst.data_ptr()
    assert tables(c.cst, E, H)[0] == 2 and c.s2c is not None and c2.cst is c.cst and c2.s2c is c.s2c and c._wptr == c2._wptr and c._wptr[3] == c.s2c.data_ptr()
    assert "remade" not in c._csh and c._csv == c._cs_ver() == c2._csv
    # 1. the scales of the weights of one scale, written into the SAME tensor
    pk[3].copy_(inputs.preshuffle_mxfp4(W)[3])
    yq, yc = run(q), run(c)  # (c: this launch sees the counter)
    verify(c, iW, yc)
    verify(d, iW, run(d))
    assert same(yc, yq) and tables(c.cst, E, H)[0] == 0 and int(c.cs_exp.abs().sum()) == 0  # exponents of zero: plain q15's bits ..
    assert c.s2c is None and c._wptr == q._wptr and c._wptr[3] == pk[3].data_ptr() and c.cst.data_ptr() == tab and c._csh["remade"] == 1  # .. on the caller's scales
    yc2 = run(c2)  # the other build: the pointers at its own next launch, nothing is made twice
    assert same(yc2, yq) and c2.s2c is None and c2._wptr == c._wptr and c._csh["remade"] == 1
    # 2. other scales through a VIEW of the tensor (the counter is the tensor's); the second build launches first
    pk[3].view(-1)[:] = inputs.preshuffle_mxfp4(U)[3].view(-1)
    yc2 = run(c2)
    verify(c2, iU, yc2)
    s, sl, buf, fold = Z.cs_tables(c.cfg, pk[2], pk[3])  # what a new op makes of the tensors as they are now
    assert tables(c2.cst, E, H)[0] == 3 and torch.equal(c2.cst, buf) and torch.equal(c2.s2c, fold) and torch.equal(c2.cs_exp, s) and torch.equal(c2.cs_layer, sl)
    assert c2.cst.data_ptr() == tab and c2._wptr[3] == c2.s2c.data_ptr() != pk[3].data_ptr() and c._csh["remade"] == 2
    yc = run(c)
    assert same(yc, yc2) and c.s2c is c2.s2c and c._wptr == c2._wptr and c._csh["remade"] == 2
    verify(d, iU, run(d))  # (plain q15 on U is not asked: channel 37 costs its slot neighbors bits there)
    assert all(o.status() == 0 and o.retries == 0 and o.wide_fallbacks == 0 for o in (c, c2, q, d))
    # 3. a write torch does NOT count: the launch cannot see it; cs_remake() makes the tables again for the op's builds
    op = ZO.ZMoeOp(H=H, I=W.I, E=E, K=W.K, w_dtype="fp4", packed=pk, slab_q15=True, slab_cs=True)
    b = op.build(16)
    yb = run(b)
    assert same(yb, yc2) and tables(b.cst, E, H)[0] == 3
    ver = b._cs_ver()
    pk[3].data.copy_(inputs.preshuffle_mxfp4(V)[3])  # V's scales again, through .data
    assert b._cs_ver() == ver == b._csv and tables(b.cst, E, H)[0] == 3  # (not counted: the tables are still U's)
    assert op.cs_remake() == 1 and tables(b.cst, E, H)[0] == 2 and b._csh["remade"] == 1
    verify(b, iV, run(b))
    assert op.status() == 0 and op.wide_fallbacks == 0 and ZO.ZMoeOp(H=H, I=W.I, E=E, K=W.K, w_dtype="fp4", packed=pk).cs_remake() == 0
    _forget(W)
    del c, c2, q, d, op, b, pk, W, V, U
    _free()


# ------------------------------------------------------------------------------------------- launches: DeepSeek-V3
POINTS = [(64, "replay:decode", 16), (300, "zipf", 32), (1024, "replay:prefill", 64), (2048, "uniform", 128)]  # M, routing, the rule's tile height


@pytest.fixture(scope="module")
def dsv3():
    """ONE weight set, three down projections.  As it is (one scale): plain q15 and q15 with the flag.  B: channel 1000
    times 2^6 and channel 3301 times 2^4 in every expert (the layer's exponents alone).  C: B with channel 5000 times 2^10
    in every second expert (the others get factors of their own).  B, C: the default op, plain q15, q15 with the flag,
    and plain q15 on the same weights with the flag's exponents folded into their scales."""
    W = inputs.make_weights("dsv3", "mxfp4", False, 5)
    kw = dict(H=W.H, I=W.I, E=W.E, K=W.K, w_dtype="fp4")
    pk0 = inputs.preshuffle_mxfp4(W)
    out = dict(W=W, q0=ZO.ZMoeOp(packed=pk0, slab_q15=True, **kw), c0=ZO.ZMoeOp(packed=pk0, slab_q15=True, slab_cs=True, **kw))
    out["c2"], out["c3"] = (ZO.ZMoeOp(packed=pk0, slab_q15=True, slab_cs=v, **kw) for v in (2, 3))  # the reducers' other two loops, on exponents of zero
    k = torch.zeros((W.E, W.H), dtype=torch.int64, device=DEV)
    k[:, 1000], k[:, 3301] = 6, 4
    for name in "BC":
        if name == "C":
            k[1::2, 5000] = 10
        V = scaled_copy(W, k)
        pk = (pk0[0], pk0[1]) + inputs.preshuffle_mxfp4(V)[2:]
        d, q, c = ZO.ZMoeOp(packed=pk, **kw), ZO.ZMoeOp(packed=pk, slab_q15=True, **kw), ZO.ZMoeOp(packed=pk, slab_q15=True, slab_cs=True, **kw)
        b = c.build(16)
        f = ZO.ZMoeOp(packed=(pk[0], pk[1], pk[2], folded_scales(V, b.cs_exp)), slab_q15=True, **kw)
        out[name] = (V, d, q, c, f)
    k[:] = 0
    k[1::2, 2999] = 20  # D (the check's form h:20:2999): one channel 2^20 in every second expert: own exponents up to 16
    V = scaled_copy(W, k)
    pk = (pk0[0], pk0[1]) + inputs.preshuffle_mxfp4(V)[2:]
    c = ZO.ZMoeOp(packed=pk, slab_q15=True, slab_cs=True, **kw)
    f = ZO.ZMoeOp(packed=(pk[0], pk[1], pk[2], folded_scales(V, c.build(16).cs_exp)), slab_q15=True, **kw)
    out["D"] = (V, c, f)
    yield out
    out.clear()
    del W, pk0, V, pk, d, q, c, f, b
    _free()


@pytest.mark.parametrize("M,routing,bm", POINTS)
def test_zero_exponents_dsv3(dsv3, M, routing, bm):
    """DeepSeek-V3, weights of one scale, the rule's grid, every tile height: every exponent is 0, the op reads the
    caller's scales and the flag's bits are plain q15's (the reducers' batched path); so are the bits of the reducers'
    other two loops (slab_cs = 2: the layer's factors behind the sum; 3: an expert's own per route), run on factors of 1."""
    q0, c0, W = dsv3["q0"], dsv3["c0"], dsv3["W"]
    inp = inputs.make_inputs(M, routing, W, 7)  # (x and the routing: no reference is read)
    yq, yc = (o(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(M, W.H)) for o in (q0, c0))
    b = c0.build_for(M)
    assert b is c0._last and b.cfg.BM == bm and b.cfg.CS and b.cfg.slab_half == "q15" and not q0._last.cfg.CS
    assert dataclasses.replace(b.cfg, slab_cs=False) == q0._last.cfg
    hdr, tl, tr = tables(b.cst, W.E, W.H)
    assert int(b.cs_exp.abs().sum()) == 0 and hdr == 0 and bool((tl == 1).all()) and bool((tr == 1).all())
    assert c0.buffer_bytes()["cs"] == Z.CS_HDR + 4 * W.H + 4 * W.E * W.H and b.s2c is None and b._wptr == q0._last._wptr
    assert same(yq, yc) and bool(torch.isfinite(yc.float()).all())
    assert c0.status() == 0 and c0.retries == 0 and c0.wide_fallbacks == 0 and len({id(v.cst) for v in c0._ops.values() if v.cfg.CS}) == 1
    for v, name in ((2, "c2"), (3, "c3")):
        o = dsv3[name]
        y = o(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(M, W.H))
        bv = o.build_for(M)
        assert same(yq, y), v
        assert tables(bv.cst, W.E, W.H)[0] == v and bv.s2c is not None and bv._wptr[3] == bv.s2c.data_ptr() != q0._last._wptr[3]
        assert torch.equal(bv.s2c, q0._last.s2.reshape(-1)[: bv.s2c.numel()]) and o.status() == 0 and o.wide_fallbacks == 0


def _scaled(dsv3, name, M, routing, bm, skip):
    """One input on a scaled down projection: the goal matrix's rule for the flag's output and for the default's; plain q15 has
    many elements more outside the tolerance; two launches with the flag are bit-equal; and the flag's output IS plain
    q15's on the folded weights, every column but `skip` times 2^sl of its channel, to the bit."""
    V, d, q, c, f = dsv3[name]
    inp = inputs.make_inputs(M, routing, V, 9180 + bm)
    yd, yq, yc, yf = (o(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(M, V.H)) for o in (d, q, c, f))
    b = c.build_for(M)
    assert b is c._last and b.cfg.BM == bm and b.cfg.CS
    (sc, nc), (sd, nd), nq = goal_status(inp, yc), goal_status(inp, yd), GM.measure(yq, inp.reference())[1]
    assert sc in ("PASS", "PASS(ties)") and sd in ("PASS", "PASS(ties)"), (sc, nc, sd, nd)
    assert nq >= nd + (10 if M < 100 else 100) and nc <= nd + 16, (nd, nq, nc)  # plain q15: the slot neighbors of the scaled channels are outside
    assert same(yc, c(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(M, V.H)))
    cols = torch.ones(V.H, dtype=torch.bool, device=DEV)
    cols[skip] = False
    assert torch.equal(yc.float()[:, cols], (yf.float() * torch.ldexp(torch.ones(V.H, device=DEV), b.cs_layer))[:, cols]) and not same(yc, yq)
    assert all(o.status() == 0 and o.retries == 0 and o.wide_fallbacks == 0 for o in (d, q, c, f))
    inp._ref.clear()
    return b


@pytest.mark.parametrize("M,routing,bm", [POINTS[0], POINTS[2], POINTS[3]])
def test_layer_exponents_dsv3(dsv3, M, routing, bm):
    """Channels of another scale in EVERY expert (64 x, 16 x): the layer's exponents carry them, no expert has factors
    of its own (the header's word is 2: the reducers run plain q15's loop and multiply once behind the sum)."""
    b = _scaled(dsv3, "B", M, routing, bm, [])
    s, sl = b.cs_exp, b.cs_layer
    assert int(sl[1000]) in (3, 4) and int(sl[3301]) in (1, 2) and int((sl != 0).sum()) == 2 and torch.equal(s, sl[None].expand_as(s))
    assert tables(b.cst, 256, 7168)[0] == 2 and bool((tables(b.cst, 256, 7168)[2] == 1).all()) and b.s2c is not None


@pytest.mark.parametrize("M,routing,bm", [POINTS[1], POINTS[2]])
def test_own_factors_dsv3(dsv3, M, routing, bm):
    """One channel 1024 x in every second expert: the layer's exponent is theirs, and in the other experts the slot
    follows it down with factors of its own (the header's word is 3: the reducers' per-route loop).  The exact
    comparison leaves that slot's 8 columns out (their exponents differ from expert to expert)."""
    own = slot_of(7168, 5000)
    b = _scaled(dsv3, "C", M, routing, bm, own)
    s, sl = b.cs_exp, b.cs_layer
    assert int(sl[5000]) in (7, 8) and int((sl != 0).sum()) == 3 and bool((s[1::2] == sl[None]).all()) and bool((s[:, 5000] == sl[5000]).all())
    assert bool((s[0::2][:, [j for j in own if j != 5000]] >= 3).all()) and int((s != sl[None]).any(0).sum()) == 7
    assert tables(b.cst, 256, 7168)[0] == 3 and bool((tables(b.cst, 256, 7168)[2] != 1).any()) and b.s2c is not None


def test_layer_exponents_small_shares_dsv3(dsv3):
    """The layer's loop in the reducers' path of SMALL SHARES on DeepSeek-V3 (the header's word 2): at M 300 a share
    crosses token rows and leaves fragments of a few lines (the three points of test_layer_exponents_dsv3 leave none).
    The goal's rule, and to the bit plain q15's output on the folded weights, every column times 2^sl."""
    V, d, q, c, f = dsv3["B"]
    M, routing, bm = POINTS[1]
    inp = inputs.make_inputs(M, routing, V, 9180 + bm)
    yc, yf = (o(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(M, V.H)) for o in (c, f))
    b = c.build_for(M)
    assert b is c._last and b.cfg.BM == bm and b.cfg.CS and tables(b.cst, 256, 7168)[0] == 2
    sc, nc = goal_status(inp, yc)
    assert sc in ("PASS", "PASS(ties)"), (sc, nc)
    assert torch.equal(yc.float(), yf.float() * torch.ldexp(torch.ones(V.H, device=DEV), b.cs_layer)) and not same(yc, yf)
    assert same(yc, c(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(M, V.H)))
    assert all(o.status() == 0 and o.retries == 0 and o.wide_fallbacks == 0 for o in (c, f))
    inp._ref.clear()


@pytest.mark.parametrize("M,routing,bm", [(48, "replay:decode", 16), (300, "zipf", 32), (2048, "zipf", 128)])
def test_large_own_exponents_dsv3(dsv3, M, routing, bm):
    """The check's form: one channel 2^20 in every second expert, the other experts
    with factors of their own up to 2^16.  The reducers' per-route loop made NaNs there (factor x the scale of a slot
    beyond a route's writers) and the call was recomputed with fp32 partials: 20 of 20 launches at M 2048 zipf, 2.1 x the
    time.  Now: no status and no recompute, the goal matrix's rule, two launches bit-equal, and to the bit plain q15's output
    on the folded weights, every column but the slot's 8 times 2^sl."""
    V, c, f = dsv3["D"]
    inp = inputs.make_inputs(M, routing, V, 9180 + bm)
    yc, yf = (o(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(M, V.H)) for o in (c, f))
    b = c.build_for(M)
    assert b is c._last and b.cfg.BM == bm and b.cfg.CS
    s, sl = b.cs_exp, b.cs_layer
    own = slot_of(7168, 2999)
    assert tables(b.cst, 256, 7168)[0] == 3 and int(sl[2999]) in (17, 18) and int((sl != 0).sum()) == 1 and 14 <= int((s - sl[None]).max()) <= 16
    assert c.status() == 0 and c.wide_fallbacks == 0 and c.retries == 0 and bool(torch.isfinite(yc.float()).all())  # no fp32 recompute
    sc, nc = goal_status(inp, yc)
    assert sc in ("PASS", "PASS(ties)"), (sc, nc)
    assert same(yc, c(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(M, V.H))) and c.wide_fallbacks == 0
    cols = torch.ones(V.H, dtype=torch.bool, device=DEV)
    cols[own] = False
    assert torch.equal(yc.float()[:, cols], (yf.float() * torch.ldexp(torch.ones(V.H, device=DEV), sl))[:, cols]) and not same(yc, yf)
    assert f.status() == 0 and f.wide_fallbacks == 0
    inp._ref.clear()


def test_fast_op_follows_the_weights_dsv3(dsv3):
    """ZMoeOp(fast=True) has the exponents in its preset  and picks its builds and its line
    BY THE WEIGHTS, from the word of the tables' header (kernel/op.py _cs_word).  DeepSeek-V3, three down projections:
    one scale (word 0): the builds WITHOUT the exponents (the fast builds of the tag zmoe-r14) from FAST_LINE (M 27) on:
    the configuration and the bits of ZMoeOp(fast=True, slab_cs=False); B (the layer has exponents, word 2): the builds
    with them from FAST_LINE_CS on; C (an expert has factors of its own, word 3): from FAST_LINE_OWN on.  Below
    FAST_LINE no table is made; the first call above it makes them; between FAST_LINE and the line in force a call runs
    the build of fast=False: the default op's configuration and BITS; from the line on: the goal matrix's rule, twice the same
    bits.  slab_cs named next to the flag (True; 2: a measurement) is the caller's: the build with the exponents from
    FAST_LINE on.  After the caller wrote other scales into the same tensor the builds and the line follow."""
    W = dsv3["W"]
    H = W.H
    kw = dict(H=H, I=W.I, E=W.E, K=W.K, w_dtype="fp4")
    first = lambda line: line * 256 // H + 1  # noqa: E731
    run = lambda o, i: o(i.x, i.topk_ids, i.topk_w, y=nan_y(i.M, H))  # noqa: E731
    made = {}
    for name, word, line in (("W", 0, ZO.FAST_LINE), ("B", 2, ZO.FAST_LINE_CS), ("C", 3, ZO.FAST_LINE_OWN)):
        V, b0 = (W, dsv3["c0"].build(16)) if name == "W" else (dsv3[name][0], dsv3[name][3].build(16))
        pk = (b0.w1, b0.s1, b0.w2, b0.s2.clone() if name == "B" else b0.s2)  # (B: its scales are written below; the fixture's ops keep theirs)
        fast, plain = ZO.ZMoeOp(packed=pk, fast=True, **kw), ZO.ZMoeOp(packed=pk, **kw)
        assert fast.line == ZO.FAST_LINE and fast._csw is None and fast._cst is None and fast._has_w
        inp = inputs.make_inputs(26, "replay:decode", V, 3)  # below FAST_LINE: the default build; no table is made for it
        assert same(run(fast, inp), run(plain, inp)) and fast._last.cfg == plain._last.cfg and fast._csw is None and fast._cst is None and set(fast._ops) == {(16, "fp32")}
        m = first(line)
        for M in sorted({27, m - 1} - {26}):
            inp = inputs.make_inputs(M, "replay:decode", V, 3)
            y = run(fast, inp)
            t = fast._cst  # the first call above FAST_LINE made the tables: their holder is the q15 build with the exponents
            assert fast._csw == word and fast.line == line and t.cfg.CS and t.cfg.slab_cs is True and t._csh["word"] == word and tables(t.cst, W.E, H)[0] == word, (name, M)
            if M < m:  # between FAST_LINE and the line of these weights: the default op's build and bits; the holder is not launched
                assert same(y, run(plain, inp)) and fast._last.cfg == plain._last.cfg and fast.build_for(M) is fast._last and not fast.packs(M), (name, M)
                assert set(fast._ops) == {16, (16, "fp32")} and fast._ops[16] is t and t._cap is None
        inp = inputs.make_inputs(m, "replay:decode", V, 3)  # from the line on: the fast build
        y = run(fast, inp)
        b = fast._last
        assert fast.packs(m) and b is fast.build_for(m) is fast._ops[16] and b.cfg.slab_half == "q15" and b.cfg.pcut == 4 and set(fast._ops) == {16, (16, "fp32")}
        if word == 0:  # one scale: the build WITHOUT the exponents = the build of ZMoeOp(fast=True, slab_cs=False), and its bits; the holder was never launched
            tag = ZO.ZMoeOp(packed=pk, fast=True, slab_cs=False, **kw)
            assert not b.cfg.CS and b.cfg.slab_cs is False and same(y, run(tag, inp)) and b.cfg == tag._last.cfg and fast._cst is not b and fast._cst._cap is None
            named = ZO.ZMoeOp(packed=pk, fast=True, slab_cs=True, **kw)  # named: the caller's: the build with the exponents (zero: the same bits)
            assert same(y, run(named, inp)) and named._last.cfg.CS and named._csw is None and named.line == ZO.FAST_LINE and tables(named._last.cst, W.E, H)[0] == 0
        else:  # exponents: the build with them (the tables' holder)
            assert b is fast._cst and b.cfg.CS and b.s2c is not None
        st, nbad = goal_status(inp, y)
        assert st in ("PASS", "PASS(ties)") and same(y, run(fast, inp)) and not same(y, run(plain, inp)), (name, st, nbad)
        assert fast.status() == 0 and fast.retries == 0 and fast.wide_fallbacks == 0 and plain.status() == 0
        inp._ref.clear()
        made[name] = (fast, plain, pk, y, inp, V)
    # the measurement value named next to the flag: the forced copy from FAST_LINE on, whatever the header says; on weights of one scale its bits are the fast op's
    fast0, _, pk0, _, _, _ = made["W"]
    f2 = ZO.ZMoeOp(packed=pk0, fast=True, slab_cs=2, **kw)
    i27 = inputs.make_inputs(27, "replay:decode", W, 3)
    y27 = run(fast0, i27)
    assert same(run(f2, i27), y27) and f2.line == ZO.FAST_LINE and f2._csw is None and f2._last.cfg.CS and f2._last.cfg.slab_cs == 2 and tables(f2._last.cst, W.E, H)[0] == 2
    # the caller writes the scales of the one-scale weights into B's tensor: the next call above FAST_LINE sees the counter: the tables
    # again (word 0), the build with the exponents is dropped, the line is FAST_LINE: the bits of the op on the one-scale weights
    fast, plain, pk, _, inpm, V = made["B"]
    keep = pk[3].clone()
    pk[3].copy_(pk0[3])
    y = run(fast, i27)
    assert fast._csw == 0 and fast.line == ZO.FAST_LINE and fast._cst._csh["remade"] == 1 and not fast._last.cfg.CS and fast._ops[16] is not fast._cst and same(y, y27)
    assert same(run(fast, inpm), run(fast0, inpm)) and fast.status() == 0 and fast.wide_fallbacks == 0
    # ... and B's scales back: word 2 again, the builds with the exponents; M 27 is below their line: the default build of the weights as they are now
    pk[3].copy_(keep)
    y = run(fast, i27)
    assert fast._csw == 2 and fast.line == ZO.FAST_LINE_CS and fast._cst._csh["remade"] == 2 and fast._ops[16] is fast._cst and same(y, run(plain, i27)) and fast._last.cfg == plain._last.cfg
    ym = run(fast, inpm)
    assert fast._last is fast._cst and same(ym, made["B"][3]) and fast.status() == 0 and fast.wide_fallbacks == 0  # (the bits of the first call on these weights)
    assert fast.cs_remake() == 1 and fast._csw == 2 and plain.cs_remake() == 0
    made.clear()
    del fast, plain, fast0, f2, pk, pk0, keep
    _free()
