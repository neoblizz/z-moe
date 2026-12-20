"""The workloads of zmoe.workloads under the names of the kernel's arguments.

The kernel calls its arguments Wg, Wu, W2, topk_w and w_dtype, and its tests were written with those names.  This
module keeps them by returning the objects of zmoe.workloads with the old attribute names added and by mapping
the old function names onto the public functions.  The values are those of the public functions, bit for bit.

    old name                       public name
    W.W1, W.W2                     W.gate_up, W.down
    W.Wg, W.Wu                     W.gate, W.up
    W.w1_q, W.w1_s                 W.gate_up_codes, W.gate_up_scales
    W.w2_q, W.w2_s                 W.down_codes, W.down_scales
    W.w_dtype                      W.weight_format
    inp.topk_w                     inp.topk_weights
    preshuffle_mxfp4(W)            W.packed()
    reference(x, ids, w, W1, W2)   zmoe.reference.moe_ffn_reference(x, ids, w, gate, up, down)
    compare(y, ref)                zmoe.reference.tolerance(y, ref)
    mxfp4_quant, mxfp4_dequant     zmoe.mxfp4.quantize, dequantize
    e8m0_shuffle                   zmoe.mxfp4.shuffle_scales

Replayed routing ("replay:<kind>") reads the routing trace named by the environment variable ZMOE_ROUTING_TRACE.
"""
import dataclasses

from zmoe import mxfp4, workloads
from zmoe.reference import moe_ffn_reference, tolerance
from zmoe.workloads import SHAPES, load_trace, make_routing, replay_layers, replay_routing  # noqa: F401


def _alias(name):
    return property(lambda self: getattr(self, name), lambda self, value: setattr(self, name, value))


class Weights(workloads.Weights):
    """zmoe.workloads.Weights with the kernel's names for its tensors."""

    W1 = _alias("gate_up")
    W2 = _alias("down")
    w1_q = _alias("gate_up_codes")
    w1_s = _alias("gate_up_scales")
    w2_q = _alias("down_codes")
    w2_s = _alias("down_scales")
    w_dtype = _alias("weight_format")
    Wg = property(lambda self: self.gate)
    Wu = property(lambda self: self.up)


class MoEInputs(workloads.MoEInputs):
    """zmoe.workloads.MoEInputs with topk_w for topk_weights."""

    topk_w = _alias("topk_weights")

    def reference(self, round_h=True, act="silu"):
        key = (round_h, act)
        if key not in self._ref:
            self._ref[key] = reference(self.x, self.topk_ids, self.topk_w, self.W.W1, self.W.W2, round_h, act)
        return self._ref[key]


def _as(cls, obj):
    return cls(*(getattr(obj, f.name) for f in dataclasses.fields(obj)))


def make_weights(shape="dsv3", w_dtype="bf16", shared=False, seed=0, device="cuda"):
    return _as(Weights, workloads.make_weights(shape, w_dtype, shared, seed, device))


def make_inputs(M, routing="uniform", weights=None, seed=0, **wkw):
    W = weights if weights is not None else make_weights(seed=seed, **wkw)
    return _as(MoEInputs, workloads.make_inputs(M, routing, W, seed))


def preshuffle_mxfp4(W):
    """(w1, s1, w2, s2) uint8: the packed MXFP4 weights in the byte order the kernel reads."""
    return W.packed()


def reference(x, topk_ids, topk_w, W1, W2, round_h=True, act="silu"):
    """fp64 reference.  x [M, H]; topk_ids, topk_w [M, K]; W1 [E, 2I, H] (gate rows, then up rows); W2 [E, H, I]."""
    assert act == "silu", act
    I = W2.shape[2]  # noqa: E741
    return moe_ffn_reference(x, topk_ids, topk_w, W1[:, :I], W1[:, I:], W2, round_h=round_h)


compare = tolerance
mxfp4_quant = mxfp4.quantize
mxfp4_dequant = mxfp4.dequantize
e8m0_shuffle = mxfp4.shuffle_scales
