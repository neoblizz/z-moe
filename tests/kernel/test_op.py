"""Tests of ZMoeOp (zmoe/kernel/op.py), the op that picks its tile height, of the deferred status check, and of
the hygiene of the kernel's modules, which read no environment variable and have no build switch.

    python -m pytest tests/kernel/test_op.py
"""

import dataclasses
import inspect
import re

import pytest
import torch

from support import inputs
from zmoe.kernel import cut as ZC
from zmoe.kernel import op as ZO
from zmoe.kernel import zmoe as Z

pytestmark = pytest.mark.gpu

DEV = "cuda"
GS = [1, 2, 7, 64, 255, 256, 257]
inputs.SHAPES.setdefault("cut_small", (16, 4, 256, 512))  # E, K, H, I


def close(inp, y):
    """Against the fp64 reference: strict up to M = 700 (as tests/kernel/test_work_cut.py on this shape); above, the
    acceptance of test_dsv3_cut (a few elements at bf16 rounding ties of h: 1 - 8 of up to 537 600 here)."""
    m = inputs.compare(y, inp.reference())
    assert not m["nan"] and m["cos"] > 0.99999 and m["n_bad"] <= (0 if inp.M <= 700 else 100), (inp.M, m)


def test_tile_height_closed_form():
    # DeepSeek-V3 (E 256, K 8): twice the mean rows per expert, as a power of two in [16, 128]
    assert [ZO.tile_height(M, 8, 256) for M in (1, 4, 16, 64, 256, 257, 512, 513, 1024, 1025, 2048, 4096, 1 << 20)] == [16, 16, 16, 16, 16, 32, 32, 64, 64, 128, 128, 128, 128]
    assert [ZO.tile_height(M, 8, 128) for M in (128, 256, 257, 512, 1024, 2048)] == [16, 16, 32, 32, 64, 128]  # Qwen3-30B-A3B: fewer experts than CUs
    assert [ZO.tile_height(M, 8, 512) for M in (512, 513, 1024)] == [16, 32, 32]  # more experts than CUs
    assert ZO.tile_height(4096, 8, 256, top=64) == 64  # bf16 weights
    for M in range(1, 3000, 7):
        for K, E in ((8, 256), (4, 16), (9, 257), (2, 8)):
            b = ZO.tile_height(M, K, E)
            d = max(E, 256)
            assert b in (16, 32, 64, 128) and (b == 128 or b * d >= 2 * M * K) and (b == 16 or (b // 2) * d < 2 * M * K)


def test_production_modules_read_no_environment_and_have_no_build_switches():
    for mod in (Z, *Z.PARTS, ZC, ZO):
        src = inspect.getsource(mod)
        assert not re.search(r"\benviron\b|\bgetenv\b|^import os|^from os", src, re.M), mod.__name__
        assert "ZMOE_ABL" not in src and not re.search(r"\bABL\b|\bSNAP_F\b", src), mod.__name__
    assert not hasattr(Z, "ABL") and not hasattr(ZC, "SNAP_F") and not hasattr(ZC, "FLAT")
    fields = {f.name for f in dataclasses.fields(Z.ZMoeConfig)}
    assert not {"SNAP_F", "SNAP_S"} & fields


@pytest.fixture(scope="module")
def small():
    W = inputs.make_weights("cut_small", "mxfp4", seed=3)
    return ZO.ZMoeOp(H=W.H, I=W.I, E=W.E, K=W.K, w_dtype="fp4", packed=inputs.preshuffle_mxfp4(W)), W


@pytest.mark.parametrize("routing", ["uniform", "zipf", "balanced"])
@pytest.mark.parametrize("M,bm,force", [(1, 16, None), (5, 16, None), (300, 16, None), (513, 32, None), (700, 32, None), (1100, 64, None), (2100, 128, None),
                                        (5, 16, 128), (40, 16, 32), (100, 16, 64), (300, 16, 128), (700, 32, 16)])
def test_op_picks_and_is_correct(small, routing, M, bm, force):
    """force: a height given by the caller (bm=) instead of the rule's."""
    op, W = small
    assert op.tile_height(M) == bm
    bm = force or bm
    inp = inputs.make_inputs(M, routing, weights=W, seed=5)
    for g in GS + [None]:
        y = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=torch.full((M, W.H), float("nan"), dtype=torch.bfloat16, device=DEV), bm=force)
        close(inp, y)
        assert op.status() == 0
        # the same bits as the build of that height called directly (the op adds nothing but the choice)
        y1 = op.build(bm)(inp.x, inp.topk_ids, inp.topk_w, g=g, y=torch.full((M, W.H), float("nan"), dtype=torch.bfloat16, device=DEV))
        assert torch.equal(y.view(torch.int16), y1.view(torch.int16))
    assert op._last.cfg.BM == bm and op.retries == 0
    assert len({id(b.w1) for b in op._ops.values()}) == 1  # one set of weights for every height


def test_bf16_weights_stop_at_64():
    W = inputs.make_weights("toy", "bf16", seed=1)
    op = ZO.ZMoeOp(H=W.H, I=W.I, E=W.E, K=W.K, Wg=W.Wg, Wu=W.Wu, W2=W.W2)
    for M in (3, 600, 1100, 2100):
        inp = inputs.make_inputs(M, "uniform", weights=W, seed=2)
        y = op(inp.x, inp.topk_ids, inp.topk_w)
        close(inp, y)
    assert sorted(op._ops) == [16, 32, 64] and op.tile_height(2100) == 64


def test_deferred_check(small):
    op, W = small
    ys, refs = [], []
    for i, M in enumerate((1, 700, 700, 2100, 5, 5, 5)):  # heights change in between: the earlier build is checked first
        inp = inputs.make_inputs(M, "uniform", weights=W, seed=20 + i)
        y = op(inp.x, inp.topk_ids, inp.topk_w, check="next")
        assert op._last._defer and op._last._pending == 1  # nothing read yet for this launch
        ys.append(y)
        refs.append(inp)
    op.finish()
    assert all(not b._defer and b._pending == 0 for b in op._ops.values()) and op.status() == 0 and op.retries == 0
    for y, inp in zip(ys, refs):
        close(inp, y)


def test_deferred_check_repairs_a_failed_direct_plan():
    """An expert with more than BM rows under the route plan (duplicate ids in a token): the status word is raised
    and the launch is repeated through the sorter -- with check="next" at the start of the next call."""
    W = inputs.make_weights("cut_small", "mxfp4", seed=3)
    op = Z.ZMoe(Z.ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=16, w_dtype="fp4"), packed=inputs.preshuffle_mxfp4(W))
    M = 16
    inp = inputs.make_inputs(M, "uniform", weights=W, seed=4)
    ids = inp.topk_ids.clone()
    ids[:, :2] = 3  # expert 3 gets 2 M = 32 rows > BM
    ids = ids.contiguous()
    assert op.cfg.direct_ok(M) == 1
    y = op(inp.x, ids, inp.topk_w, check="next", y=torch.full((M, W.H), float("nan"), dtype=torch.bfloat16, device=DEV))
    assert op._defer
    y2 = op(inp.x, inp.topk_ids, inp.topk_w)  # the next call: reads the status of the first, repairs it, then runs
    assert op.fallbacks == 1 and not op._defer and op.status() == 0
    m = inputs.compare(y2, inp.reference())
    assert not m["nan"] and m["n_bad"] == 0, m
    # the contract for duplicate ids is the sorter path's result (tests/kernel/test_decode_plans.py): bit-equal to it
    ys = op(inp.x, ids, inp.topk_w, direct=False)
    assert torch.equal(y.view(torch.int16), ys.view(torch.int16))


def test_arena_layout_closed_form():
    offs, end = Z.arena_layout([1, Z.ARENA_ALIGN, Z.ARENA_ALIGN + 1, 0, 5])
    assert offs == [0, Z.ARENA_ALIGN, 2 * Z.ARENA_ALIGN, 4 * Z.ARENA_ALIGN, 4 * Z.ARENA_ALIGN] and end == 5 * Z.ARENA_ALIGN


@pytest.mark.parametrize("routing,M", [("uniform", 1), ("zipf", 37), ("uniform", 256), ("zipf", 700), ("balanced", 1500)])
def test_own_allocator_one_arena_same_bits(small, routing, M):
    """alloc=: every work buffer of a build is a view of ONE arena from the caller's allocator, at 2 MiB multiples;
    the result has the bits of the default op (torch allocations) for every grid."""
    op0, W = small
    got = []

    def alloc(n):
        got.append(torch.empty(n + 4096, dtype=torch.uint8, device=DEV)[:n])
        return got[-1]

    op = ZO.ZMoeOp(H=W.H, I=W.I, E=W.E, K=W.K, w_dtype="fp4", packed=(op0.build(16).w1, op0.build(16).s1, op0.build(16).w2, op0.build(16).s2), alloc=alloc)
    inp = inputs.make_inputs(M, routing, W, 5)
    for g in [None] + GS:
        y0 = op0(inp.x, inp.topk_ids, inp.topk_w, g=g)
        y1 = op(inp.x, inp.topk_ids, inp.topk_w, g=g)
        assert torch.equal(y0.view(torch.int16), y1.view(torch.int16)), (M, routing, g)
    assert op.status() == 0 and op.retries == 0
    close(inp, y1)
    b = op.build(op.tile_height(M))
    lo, hi = b.arena.data_ptr(), b.arena.data_ptr() + b.arena.numel()
    ts = (b.sorted_ids, b.sorted_w, b.sorted_e, b.num_valid, b.cuts, b.rmeta, b.ws, b.hs, b.flags, b.ps, b.sorter_sink)
    spans = sorted((t.data_ptr(), t.data_ptr() + t.numel() * t.element_size()) for t in ts if t is not b.cuts)
    assert all(lo <= s and e <= hi for s, e in spans) and all(spans[i][1] <= spans[i + 1][0] for i in range(len(spans) - 1))
    assert all((s - lo) % Z.ARENA_ALIGN == 0 for s, _ in spans) and b.cuts.data_ptr() == b.num_valid.data_ptr() + Z.CUT_OFF
    assert len(got) >= 1 and any(b.arena is a for a in got)
