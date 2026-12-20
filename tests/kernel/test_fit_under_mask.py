"""Defaults of three fields, and ZMoeOp(fit_on=True) under an expert mask.

The height of the build is the shard rule's, the device may lay shorter tiles, and the result matches the masked
fp64 reference for every g of the suite.

    python -m pytest tests/kernel/test_fit_under_mask.py
"""

import dataclasses

import pytest
import torch

from support import inputs
from zmoe.kernel import op as ZO
from zmoe.kernel.zmoe import ZMoeConfig
from goal_matrix import FAR, explain_ties
from test_masked_tile_height import close, nan_y, reference, shard

pytestmark = pytest.mark.gpu

GS = [1, 2, 7, 64, 255, 256, 257, None]
inputs.SHAPES.setdefault("mask_e256", (256, 8, 256, 128))  # E, K, H, I
inputs.SHAPES.setdefault("cut_small", (16, 4, 256, 512))


def test_defaults():
    f = {x.name: x.default for x in dataclasses.fields(ZMoeConfig)}
    assert f["fit_on"] is False and f["zreg"] is None
    for lever in ("chain_on", "ksplit_on", "slab_f16", "slab_q15", "slab_bf16", "pass_cut"):
        assert f[lever] is False, lever
    c = ZMoeConfig(H=7168, I=2048, E=256, K=8, BM=128, w_dtype="fp4")
    assert not c.fit_on and c.ZR is False
    assert ZMoeConfig(H=7168, I=2048, E=256, K=8, BM=128, w_dtype="fp4", fit_on=True, slab_f16=True).ZR is True
    op, fit = ZO.ZMoeOp(H=7168, I=2048, E=256, K=8, w_dtype="fp4"), ZO.ZMoeOp(H=7168, I=2048, E=256, K=8, w_dtype="fp4", fit_on=True)
    assert [op.tile_height(M) for M in (1, 64, 256, 257, 512, 513, 1024, 1025, 2048, 4096)] == [16, 16, 16, 32, 32, 64, 64, 128, 128, 128]
    for M in (64, 300, 715, 1482, 2896, 8000):  # the shard rule comes first with and without fit_on
        for nl in (32, 64, 128):
            assert fit.tile_height(M, nl) == op.tile_height(M, nl) == ZO.masked_tile_height(M, 8, 256, nl, 128)
    for M in (300, 512, 1024, 2048, 4096):  # fit_num 4: never taller than the plain rule above 256 tokens
        assert fit.tile_height(M) == op.tile_height(M) == fit.tile_height(M, 255)


@pytest.fixture(scope="module")
def fit_small():
    W = inputs.make_weights("mask_e256", "mxfp4", seed=4)
    return ZO.ZMoeOp(H=W.H, I=W.I, E=W.E, K=W.K, w_dtype="fp4", packed=inputs.preshuffle_mxfp4(W), fit_on=True), W


@pytest.mark.parametrize("M,routing,ngpu", [(40, "uniform", 8), (300, "zipf", 8), (900, "uniform", 8), (3000, "uniform", 8), (1200, "zipf", 4), (700, "uniform", 2)])
def test_fit_op_under_shard_mask(fit_small, M, routing, ngpu):
    op, W = fit_small
    x, ids, tw, mask, nl = shard(W, M, routing, ngpu, 1, seed=M)
    m = x.shape[0]
    assert m > 0 and op.tile_height(m, nl) == ZO.masked_tile_height(m, W.K, W.E, nl, 128)
    ref = reference(W, x, ids, tw, mask)
    for g in GS:
        y = op(x, ids, tw, g=g, y=nan_y(m, W.H), expert_mask=mask)
        torch.cuda.synchronize()
        assert op.status() == 0
        nb = inputs.compare(y, ref)["n_bad"]
        if nb:  # elements outside tolerance must be bf16 rounding ties of h (the check of tests/kernel/goal_matrix.py), nothing else
            inp = inputs.MoEInputs(W, m, "shard", 0, x, ids, tw * (mask[ids.long()] != 0).float())
            adj, nfl, ntok, far, failed = explain_ties(inp, y, ref)
            print(f"\n  M={M} {routing} shards={ngpu} g={g}: {nb} element(s) outside in {ntok} token(s), cleared by {nfl} flip(s) of neurons within {far:.1e} ulp of a tie; not cleared: {failed}")
            assert not failed and nfl <= 4 * ntok and far <= FAR
            ref_g = adj
        else:
            ref_g = ref
        close(y, ref_g, m)
    assert op.retries == 0 and op.fallbacks == 0
