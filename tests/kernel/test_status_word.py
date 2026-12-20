"""ZMoe.status(): the status word and the duplicate-id stamp behind it are read as one int64 scalar.

    python -m pytest tests/kernel/test_status_word.py
"""


import pytest
import torch

from support import inputs
from zmoe.kernel.op import ZMoeOp

pytestmark = pytest.mark.gpu

DEV = "cuda"


@pytest.fixture(scope="module")
def ops():
    W = inputs.make_weights("dsv3", "mxfp4", seed=0)
    pk = inputs.preshuffle_mxfp4(W)
    kw = dict(H=W.H, I=W.I, E=W.E, K=W.K, w_dtype="fp4", packed=pk)
    return W, None, ZMoeOp(**kw)


def test_status_decode(ops):
    W, _, op = ops
    inp = inputs.make_inputs(4, "uniform", W, 3)
    y = torch.full((4, W.H), float("nan"), dtype=torch.bfloat16, device=DEV)
    op(inp.x, inp.topk_ids, inp.topk_w, y=y)
    assert op.status() == 0 and not torch.isnan(y.float()).any()
    b = op.build_for(4)
    assert b.cfg.DUP, "the default build carries the duplicate-id word"
    torch.cuda.synchronize()
    keep, ok = b.flags[:2].clone(), b._stamp_ok
    try:
        for st in (0, 1, 2, 4, 8, 1 | 8):
            for dup in (0, 1, 5, 6, 2**31 - 1):
                for sok in (0, 5, 2**31 - 2):
                    b.flags[0], b.flags[1], b._stamp_ok = st, dup, sok
                    assert b.status() == st | (16 if dup > sok else 0), (st, dup, sok)
    finally:
        b.flags[:2] = keep
        b._stamp_ok = ok
    assert op.status() == 0
    y2 = torch.full((4, W.H), float("nan"), dtype=torch.bfloat16, device=DEV)
    op(inp.x, inp.topk_ids, inp.topk_w, y=y2)  # the op is intact
    assert op.status() == 0 and torch.equal(y.view(torch.int16), y2.view(torch.int16))


