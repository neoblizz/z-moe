"""These tests check that moe_ffn returns the same result as the module and that
its cache follows the weights."""

import pytest
import torch

import zmoe
from zmoe import MoEFFN, functional, moe_ffn
from zmoe.workloads import make_inputs


@pytest.fixture(autouse=True)
def empty_cache():
    functional.clear_cache()
    yield
    functional.clear_cache()


def call(inp, W, **kw):
    kw.setdefault("backend", "reference")
    return moe_ffn(inp.x, inp.topk_ids, inp.topk_weights, W.gate, W.up, W.down, **kw)


def test_the_function_is_the_module(toy):
    inp = make_inputs(16, "uniform", toy, seed=0)
    layer = MoEFFN.from_weights(toy.gate, toy.up, toy.down, top_k=toy.K, backend="reference")
    assert torch.equal(call(inp, toy), layer(inp.x, inp.topk_ids, inp.topk_weights))
    mask = torch.arange(toy.E) % 2
    out = torch.empty(16, toy.H, dtype=torch.bfloat16)
    y = call(inp, toy, expert_mask=mask, out=out)
    assert y is out and torch.equal(y, layer(inp.x, inp.topk_ids, inp.topk_weights, expert_mask=mask))


def test_one_layer_per_set_of_weights(toy):
    inp = make_inputs(4, "uniform", toy, seed=1)
    call(inp, toy)
    (entry,) = functional._cache.values()
    call(inp, toy)
    call(make_inputs(9, "zipf", toy, seed=2), toy)
    assert list(functional._cache.values()) == [entry]  # the same layer served all three calls
    call(inp, toy, weight_format="mxfp4")
    assert len(functional._cache) == 2


def test_the_cache_keeps_the_last_four(toy):
    inp = make_inputs(4, "uniform", toy, seed=3)
    sets = [(toy.gate.clone(), toy.up.clone(), toy.down.clone()) for _ in range(functional.CACHE_SIZE + 1)]
    for gate, up, down in sets:
        moe_ffn(inp.x, inp.topk_ids, inp.topk_weights, gate, up, down, backend="reference")
    assert len(functional._cache) == functional.CACHE_SIZE
    kept = {entry[2][0].data_ptr() for entry in functional._cache.values()}
    assert sets[0][0].data_ptr() not in kept and sets[-1][0].data_ptr() in kept
    functional.clear_cache()
    assert len(functional._cache) == 0


def test_a_weight_changed_in_place_gets_a_new_layer(toy):
    inp = make_inputs(4, "uniform", toy, seed=4)
    gate, up, down = toy.gate.clone(), toy.up.clone(), toy.down.clone()
    before = moe_ffn(inp.x, inp.topk_ids, inp.topk_weights, gate, up, down, backend="reference")
    down.mul_(2)
    after = moe_ffn(inp.x, inp.topk_ids, inp.topk_weights, gate, up, down, backend="reference")
    assert torch.equal(after.float(), 2 * before.float()) and len(functional._cache) == 1


def test_a_view_of_other_shape_is_another_layer(toy):
    inp = make_inputs(4, "uniform", toy, seed=6)
    call(inp, toy)
    ids = inp.topk_ids % 8  # the first 8 experts alone: the same memory, another layer
    y = moe_ffn(inp.x, ids, inp.topk_weights, toy.gate[:8], toy.up[:8], toy.down[:8], backend="reference")
    assert len(functional._cache) == 2
    assert torch.equal(y, moe_ffn(inp.x, ids, inp.topk_weights, toy.gate, toy.up, toy.down, backend="reference"))
    assert [entry[1].num_experts for entry in functional._cache.values()] == [8, 16]


def test_mxfp4_through_the_function(toy):
    inp = make_inputs(8, "uniform", toy, seed=5)
    y = call(inp, toy, weight_format="mxfp4", fast=True)
    gate, up, down = zmoe.unpack_mxfp4(*zmoe.pack_mxfp4(toy.gate, toy.up, toy.down),
                                       hidden_size=toy.H, intermediate_size=toy.I, num_experts=toy.E)  # fmt: skip
    ref = zmoe.moe_ffn_reference(inp.x, inp.topk_ids, inp.topk_weights, gate, up, down)
    assert zmoe.tolerance(y, ref)["max_abs"] == 0.0
