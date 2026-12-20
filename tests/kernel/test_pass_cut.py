"""Tests of ZMoeConfig.pass_cut, the pass-aligned cut.  The field is off by default and part of `fast`.

With the direct plan, no more tiles than workgroups and a grid the rule does not align, every share is
s = pcut ceil(T / (pcut g)) units on ceil(T / s) workgroups, in place of the equal-unit cut.  The chains and the
partial sums per piece stay as they are.  The cut changes which workgroup owns which units, and with that the
last bits of y.

    python -m pytest tests/kernel/test_pass_cut.py
"""

import numpy as np
import pytest
import torch

from support import inputs
from zmoe.kernel import ktime
from zmoe.kernel import zmoe as Z
from test_decode_plans import nan_y
from test_any_grid import GS, routed, verify
from test_mxfp4_weights import make_op

pytestmark = pytest.mark.gpu

inputs.SHAPES.setdefault("pc_small", (160, 4, 512, 1024))  # E, K, H, I: 16 units per tile


def tiles_of(op, inp):
    cnt = torch.bincount(inp.topk_ids.flatten().long(), minlength=op.cfg.E)
    return int(((cnt + op.cfg.BM - 1) // op.cfg.BM).sum())


def share(op, inp):
    c = op.cfg
    return Z.pass_cut_share(tiles_of(op, inp), c.U, c.CUS, c.pcut, c.CUS, c.SEAM)


def workers(opk, inp):
    opk(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(inp.M, opk.cfg.H))
    t = opk.kt.decode()["ns"]
    return int((~np.isnan(t[:, ktime.T_AUX2])).sum())


@pytest.fixture(scope="module")
def pc():
    W = inputs.make_weights("pc_small", "mxfp4", seed=1)
    op = make_op(W, 16, pass_cut=True)
    ref = Z.ZMoe(Z.ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=16, w_dtype="fp4"), share=op)
    opk = Z.ZMoe(Z.ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=16, w_dtype="fp4", pass_cut=True, ktime=True), share=op)
    assert op.cfg.pcut == 4 and ref.cfg.pcut == 0 and not Z.ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K).pass_cut
    return op, ref, opk, W


def test_pass_cut_taken(pc):
    """Calls that take the cut: reference, status, the workgroups that work; and the default build's y within tolerance."""
    op, ref, opk, W = pc
    taken = 0
    for M in (72, 80, 90, 100):
        for seed in (1, 2, 3, 4):
            inp = routed(W, "uniform", M, seed)
            s = share(op, inp)
            y = op(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(M, W.H))
            verify(op, inp, y)
            assert op.status() == 0
            y0 = ref(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(M, W.H))
            if not s:
                assert torch.equal(y.view(torch.int16), y0.view(torch.int16))
                continue
            taken += 1
            T = tiles_of(op, inp) * op.cfg.U
            assert s % op.cfg.pcut == 0 and workers(opk, inp) == -(-T // s) <= op.cfg.CUS
            verify(ref, inp, y0)
    assert taken >= 6, taken
    assert op.fallbacks == 0 and op.retries == 0


@pytest.mark.parametrize("routing,M", [("uniform", 1), ("uniform", 5), ("zipf", 16), ("uniform", 40), ("one-expert", 100), ("uniform", 200), ("zipf", 256)])
def test_pass_cut_not_taken(pc, routing, M):
    """Aligned grids, more tiles than workgroups: the bits of the default build."""
    op, ref, opk, W = pc
    for seed in (1, 2):
        inp = routed(W, routing, M, seed)
        if share(op, inp):
            continue
        y = op(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(M, W.H))
        y0 = ref(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(M, W.H))
        assert torch.equal(y.view(torch.int16), y0.view(torch.int16))
        verify(op, inp, y)


@pytest.mark.parametrize("g", GS)
def test_pass_cut_explicit_grid_and_sorter(pc, g):
    """An explicit grid and the sorter plan never take the cut: the bits of the default build."""
    op, ref, opk, W = pc
    inp = routed(W, "uniform", 80, 1)
    for direct in (True, False):
        y = op(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(inp.M, W.H), direct=direct)
        y0 = ref(inp.x, inp.topk_ids, inp.topk_w, g=g, y=nan_y(inp.M, W.H), direct=direct)
        assert torch.equal(y.view(torch.int16), y0.view(torch.int16))
    ys = op(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(inp.M, W.H), direct=False)
    y0 = ref(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(inp.M, W.H), direct=False)
    assert torch.equal(ys.view(torch.int16), y0.view(torch.int16))
    assert op.status() == 0


def test_pass_cut_soak(pc):
    """Alternating inputs (a stale slab of the previous call must not pass), 200 calls."""
    op, ref, opk, W = pc
    ins = [routed(W, "uniform", 80, s) for s in (1, 2)] + [routed(W, "uniform", 90, 3)]
    want = []
    for inp in ins:
        y = op(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(inp.M, W.H))
        verify(op, inp, y)
        want.append(y.clone())
    assert any(share(op, inp) for inp in ins)
    for i in range(200):
        inp = ins[i % 3]
        y = op(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(inp.M, W.H))
        assert torch.equal(y.view(torch.int16), want[i % 3].view(torch.int16)), i
    assert op.status() == 0 and op.retries == 0 and op.fallbacks == 0


def test_pass_cut_dsv3():
    W = inputs.make_weights("dsv3", "mxfp4", seed=0)
    op = make_op(W, 16, pass_cut=True)
    opk = Z.ZMoe(Z.ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=16, w_dtype="fp4", pass_cut=True, ktime=True), share=op)
    taken = 0
    for M, routing, seed in [(64, "replay:decode", 0), (64, "replay:decode", 1), (56, "replay:decode", 2), (64, "uniform", 0), (128, "replay:decode", 0)]:
        inp = inputs.make_inputs(M, routing, W, seed)
        y = op(inp.x, inp.topk_ids, inp.topk_w, y=nan_y(M, W.H))
        verify(op, inp, y)
        assert op.status() == 0
        s = share(op, inp)
        if s:
            taken += 1
            assert workers(opk, inp) == -(-tiles_of(op, inp) * op.cfg.U // s)
    assert taken >= 2 and op.fallbacks == 0 and op.retries == 0
