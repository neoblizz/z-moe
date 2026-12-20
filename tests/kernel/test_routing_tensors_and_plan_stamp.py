"""Routing tensors that are not contiguous int32 / float32, the plan stamp at 2^31, the directory of the sorter copy.

The op converts int64 and strided ids and weights.  The plan stamp wraps without losing a duplicate that was not
read yet.  zmoe/kernel/sorter.py imports generated source only from a directory that nobody else can write.

    python -m pytest tests/kernel/test_routing_tensors_and_plan_stamp.py
"""

import dataclasses
import os
import stat

import pytest
import torch

from support import inputs
from zmoe.kernel import sorter as ZS
from zmoe.kernel import zmoe as Z
from zmoe.kernel.op import ZMoeOp

pytestmark = pytest.mark.gpu

inputs.SHAPES.setdefault("gm_small", (128, 8, 256, 512))  # E, K, H, I
GS = [1, 2, 7, 64, 255, 256, 257, None]


def nan_y(M, H):
    return torch.full((M, H), float("nan"), dtype=torch.bfloat16, device="cuda")


def close(inp, y, ref):
    m = inputs.compare(y, ref)
    if m["n_bad"] and not m["nan"]:
        from test_bf16_basics import tie_check

        ref, _ = tie_check(inp, y, ref)
        m = inputs.compare(y, ref)
    assert m["n_bad"] == 0 and not m["nan"] and m["cos"] > 0.9999, m
    return m


@pytest.fixture(scope="module")
def small():
    W = inputs.make_weights("gm_small", "mxfp4", seed=9)
    return W, inputs.preshuffle_mxfp4(W)


def test_defaults():
    f = {x.name: x.default for x in dataclasses.fields(Z.ZMoeConfig)}
    for off in ("bal_on", "bal_fb", "bal_col", "zpin", "fit_on", "chain_on", "ksplit_on", "pass_cut", "slab_f16", "slab_q15", "slab_bf16"):
        assert f[off] is False, off
    assert f["share_n"] == 1 and f["arg_gap"] is None and f["dup_check"] is True and Z.ZMoe.sorter_fix is True
    c = Z.ZMoeConfig(H=7168, I=2048, E=256, K=8, BM=128, w_dtype="fp4")
    assert c.DUP and not c.GAP and c.rcap == c.CUS  # the default: duplicate check on, no argument gaps, a reducer per CU
    b = Z.ZMoeConfig(H=7168, I=2048, E=256, K=8, BM=128, w_dtype="fp4", chain_on=True, bal_on=True)
    assert b.GAP and not b.DUP  # a bal_on build: gaps, its own plan kernel: no duplicate check
    assert Z.ZMoeConfig(H=7168, I=2048, E=256, K=8, BM=128, w_dtype="fp4", share_n=2).rcap == 120
    with pytest.raises(AssertionError):
        Z.ZMoeConfig(H=7168, I=2048, E=256, K=8, BM=128, w_dtype="fp4", chain_on=True, share_n=2)


@pytest.mark.parametrize("bm", [16, 64])
@pytest.mark.parametrize("M", [5, 33, 200, 300, 1500])
def test_ids_int64_and_strided(small, bm, M):
    """int64 ids (torch.topk) and strided ids / weights: converted by the op.  Before the conversion: a wrong y with status 0."""
    W, pk = small
    op = Z.ZMoe(Z.ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=bm, w_dtype="fp4"), packed=pk)
    inp = inputs.make_inputs(M, "uniform", weights=W, seed=40 + M)
    ref = inp.reference()
    y0 = op(inp.x, inp.topk_ids, inp.topk_w, g=7, y=nan_y(M, W.H)).clone()
    strided_ids = torch.stack([inp.topk_ids, inp.topk_ids + 1], 2)[:, :, 0]
    strided_w = torch.stack([inp.topk_w, inp.topk_w * 2], 2)[:, :, 0]
    assert not strided_ids.is_contiguous() and not strided_w.is_contiguous()
    for ids, tw in ((inp.topk_ids.long(), inp.topk_w), (strided_ids, strided_w), (inp.topk_ids, inp.topk_w.double())):
        for direct in (None, False):
            y = op(inp.x, ids, tw, g=7, y=nan_y(M, W.H), direct=direct)
            assert op.status() == 0
            close(inp, y, ref)
            if direct is None:
                assert torch.equal(y.view(torch.int16), y0.view(torch.int16))  # the same call as with the int32 tensor


@pytest.mark.parametrize("g", [7, 256, 257])
def test_duplicate_ids_int64(small, g):
    W, pk = small
    op = ZMoeOp(W.H, W.I, W.E, W.K, w_dtype="fp4", packed=pk)
    for M in (5, 33, 300):
        inp = inputs.make_inputs(M, "uniform", weights=W, seed=60 + M)
        ids = inp.topk_ids.clone()
        ids[:, 3] = ids[:, 1]
        ref = inputs.reference(inp.x, ids, inp.topk_w, W.W1, W.W2)
        y = op(inp.x, ids.long(), inp.topk_w, g=g, y=nan_y(M, W.H))
        m = inputs.compare(y, ref)
        assert m["n_bad"] == 0 and m["cos"] > 0.9999, (M, m)


def test_plan_stamp_wraps(small):
    """The plan stamp of the duplicate check is an int32 kernel argument.  At first it grew without bound: behind
    2^31 sorter-plan calls on one op the check was silently off (measured: wrong y, status 0)."""
    W, pk = small
    op = Z.ZMoe(Z.ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=16, w_dtype="fp4"), packed=pk)
    M = 300
    base = inputs.make_inputs(M, "uniform", weights=W, seed=1)
    ids = base.topk_ids.clone()
    ids[:, 1] = ids[:, 0]
    ref_dup = inputs.reference(base.x, ids, base.topk_w, W.W1, W.W2)
    ok = inputs.make_inputs(M, "uniform", weights=W, seed=2)
    op(ok.x, ok.topk_ids, ok.topk_w, g=256, y=nan_y(M, W.H))
    op._stamp = op._stamp_ok = Z.STAMP_MAX - 9
    d0, seen = op.dedups, set()
    for i in range(24):
        if i % 3 == 2:  # a call with distinct ids in between: no dedup
            d = op.dedups
            close(ok, op(ok.x, ok.topk_ids, ok.topk_w, g=256, y=nan_y(M, W.H)), ok.reference())
            assert op.dedups == d and op.status() == 0
        else:
            y = op(base.x, ids, base.topk_w, g=256, y=nan_y(M, W.H))
            m = inputs.compare(y, ref_dup)
            assert op.status() == 0 and m["n_bad"] <= 2 and m["cos"] > 0.9999, (i, op._stamp, m)
        assert 0 < op._stamp < 2**31 and op._stamp_ok <= op._stamp
        seen.add(op._stamp)
    assert op.dedups - d0 == 16 and min(seen) < 100 < Z.STAMP_MAX - 9 <= max(seen)  # it did start again


def test_plan_stamp_wrap_keeps_an_unread_duplicate(small):
    """Unchecked launches: a duplicate found before the stamp starts again is still reported behind it."""
    W, pk = small
    op = Z.ZMoe(Z.ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=16, w_dtype="fp4"), packed=pk)
    M = 300
    base = inputs.make_inputs(M, "uniform", weights=W, seed=3)
    ids = base.topk_ids.clone()
    ids[:, 1] = ids[:, 0]
    ok = inputs.make_inputs(M, "uniform", weights=W, seed=4)
    op(ok.x, ok.topk_ids, ok.topk_w, g=256, y=nan_y(M, W.H))
    op._stamp = op._stamp_ok = Z.STAMP_MAX - 1
    op(base.x, ids, base.topk_w, g=256, y=nan_y(M, W.H), check=False)  # stamp STAMP_MAX: stores it
    op(ok.x, ok.topk_ids, ok.topk_w, g=256, y=nan_y(M, W.H), check=False)  # starts again
    assert op._stamp < 10
    with pytest.raises(RuntimeError, match="names an expert twice"):
        op.finish()


def test_sorter_copy_is_private():
    """kernel/sorter.py imports generated source: only from a directory nobody else can write."""
    mod = ZS.module()
    if not ZS.fixed:
        pytest.skip("the in-tree sorter does not have the expected P23 code")
    d = os.path.dirname(mod.__file__)
    st = os.lstat(d)
    assert stat.S_ISDIR(st.st_mode) and st.st_uid == os.getuid() and not st.st_mode & 0o077, oct(st.st_mode)
    src = open(mod.__file__).read()
    assert src.count(ZS.FIX) == 1 and "p23_kernel_zfix" in src


@pytest.mark.parametrize("flags", [dict(bal_on=True), dict(bal_on=True, bal_col=True, bal_fb=True)])
def test_bal_builds_with_gaps_and_id_check(small, flags):
    """The equal-time builds with the argument gaps and the expert-id check: every g of the goal matrix, sorter plan, against the fp64 reference; repeated calls."""
    W, pk = small
    cfg = Z.ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=16, w_dtype="fp4", chain_on=True, **flags)
    assert cfg.GAP and not cfg.DUP
    op = Z.ZMoe(cfg, packed=pk)
    for M, routing in ((300, "uniform"), (1024, "zipf"), (512, "balanced")):
        inp = inputs.make_inputs(M, routing, weights=W, seed=5)
        ref = inp.reference()
        for g in GS:
            for _ in range(3):
                y = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(M, W.H))
                assert op.status() == 0
                close(inp, y, ref)
    assert op.retries == 0
