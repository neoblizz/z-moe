"""These tests check that the reference computes the formula and that the tolerance
counts what the rule says."""

import torch
import torch.nn.functional as F

from zmoe import moe_ffn_reference, tolerance
from zmoe.reference import TIE_FAR, TIE_WINDOW, explain_ties
from zmoe.workloads import make_inputs


def loop(x, topk_ids, topk_weights, gate, up, down, round_h):
    """The formula, one token and one route at a time."""
    y = torch.zeros(x.shape[0], down.shape[1], dtype=torch.float64)
    for t in range(x.shape[0]):
        for e, g in zip(topk_ids[t].tolist(), topk_weights[t].tolist()):
            if e < 0:
                continue
            h = F.silu(gate[e].double() @ x[t].double()) * (up[e].double() @ x[t].double())
            if round_h:
                h = h.float().to(torch.bfloat16).double()
            y[t] += g * (down[e].double() @ h)
    return y


def test_reference_is_the_formula(toy):
    inp = make_inputs(24, "zipf", toy, seed=1)
    for round_h in (False, True):
        y = moe_ffn_reference(inp.x, inp.topk_ids, inp.topk_weights, toy.gate, toy.up, toy.down, round_h=round_h)
        y_loop = loop(inp.x, inp.topk_ids, inp.topk_weights, toy.gate, toy.up, toy.down, round_h)
        assert y.dtype == torch.float64 and y.shape == (24, toy.H)
        assert tolerance(y.float().to(torch.bfloat16), y_loop)["n_bad"] == 0
        if not round_h:  # no rounding in between: the two orders of summation agree to fp64 rounding
            assert torch.allclose(y, y_loop, rtol=0, atol=1e-12)


def test_the_reference_next_to_the_kernel_is_the_same_function(toy):
    from zmoe.kernel.ref import zmoe_reference  # imports torch alone

    inp = make_inputs(24, "zipf", toy, seed=1)
    for round_h in (False, True):
        y = moe_ffn_reference(inp.x, inp.topk_ids, inp.topk_weights, toy.gate, toy.up, toy.down, round_h=round_h)
        y_kernel_side = zmoe_reference(inp.x, inp.topk_ids, inp.topk_weights, toy.gate, toy.up, toy.down, round_h=round_h)
        assert torch.equal(y, y_kernel_side)


def test_round_h_changes_the_result(toy):
    inp = make_inputs(8, "uniform", toy, seed=2)
    args = (inp.x, inp.topk_ids, inp.topk_weights, toy.gate, toy.up, toy.down)
    assert not torch.equal(moe_ffn_reference(*args), moe_ffn_reference(*args, round_h=False))


def test_negative_ids_and_masked_experts_are_dropped(toy):
    inp = make_inputs(16, "uniform", toy, seed=3)
    args = (inp.x, inp.topk_ids, inp.topk_weights, toy.gate, toy.up, toy.down)
    mask = torch.ones(toy.E, dtype=torch.int32)
    mask[::2] = 0
    dropped = torch.where(inp.topk_ids % 2 == 0, torch.full_like(inp.topk_ids, -1), inp.topk_ids)
    y_mask = moe_ffn_reference(*args, expert_mask=mask)
    y_ids = moe_ffn_reference(inp.x, dropped, inp.topk_weights, toy.gate, toy.up, toy.down)
    assert torch.equal(y_mask, y_ids)
    assert torch.equal(y_mask, moe_ffn_reference(*args, expert_mask=mask.bool()))
    assert torch.allclose(y_ids, loop(inp.x, dropped, inp.topk_weights, toy.gate, toy.up, toy.down, True), atol=1e-12)
    nothing = moe_ffn_reference(*args, expert_mask=torch.zeros(toy.E, dtype=torch.int32))
    assert not nothing.any()


def test_an_expert_named_twice_counts_twice(toy):
    inp = make_inputs(4, "uniform", toy, seed=4)
    ids = inp.topk_ids.clone()
    ids[:, 1] = ids[:, 0]
    merged_w = inp.topk_weights.double()  # the sum of two fp32 weights is not an fp32 value
    merged_w[:, 0] += merged_w[:, 1]
    merged_ids = ids.clone()
    merged_ids[:, 1] = -1
    y = moe_ffn_reference(inp.x, ids, inp.topk_weights, toy.gate, toy.up, toy.down)
    y_merged = moe_ffn_reference(inp.x, merged_ids, merged_w, toy.gate, toy.up, toy.down)
    assert torch.allclose(y, y_merged, rtol=0, atol=1e-12)


def test_dtype_argument(toy):
    inp = make_inputs(4, "uniform", toy, seed=5)
    args = (inp.x, inp.topk_ids, inp.topk_weights, toy.gate, toy.up, toy.down)
    y32 = moe_ffn_reference(*args, dtype=torch.float32)
    assert y32.dtype == torch.float32
    assert tolerance(y32.to(torch.bfloat16), moe_ffn_reference(*args))["n_bad"] == 0


def test_tolerance_of_the_rounded_reference_is_exact():
    ref = torch.randn(32, 64, dtype=torch.float64, generator=torch.Generator().manual_seed(0))
    result = tolerance(ref.float().to(torch.bfloat16), ref)
    assert result["n_bad"] == 0 and result["max_abs"] == 0.0 and result["nan"] is False
    assert set(result) == {"max_abs", "rel_rms", "cos", "n_bad", "nan", "rms_ref"}
    assert abs(result["rms_ref"] - float(ref.pow(2).mean().sqrt())) < 1e-15


def test_tolerance_counts_by_the_rule():
    # reference: 1.0 everywhere, so rms = 1, ulp_bf16 = 2^-7 and an element may be off by 2 * 2^-7 + 1e-3
    ref = torch.ones(4, 8, dtype=torch.float64)
    allowed = 2 * 2.0**-7 + 1e-3
    y = ref.clone()
    y[0, 0] += 2.0**-6  # two bf16 steps: inside
    y[0, 1] -= 2.0**-6
    y[1, 0] += 3 * 2.0**-7  # three steps above 1.0: outside
    y[2, 5] = 0.0  # far outside
    y = y.to(torch.bfloat16)
    result = tolerance(y, ref)
    assert 2.0**-6 <= allowed < 3 * 2.0**-7
    assert result["n_bad"] == 2
    assert result["max_abs"] == 1.0


def test_tolerance_floor_near_zero():
    # a reference element of 0 has no ulp to speak of: the rms term alone decides
    ref = torch.ones(1, 1000, dtype=torch.float64)
    ref[0, 0] = 0.0
    rms = float(ref.pow(2).mean().sqrt())
    y = ref.clone()
    y[0, 0] = 0.9e-3 * rms
    assert tolerance(y, ref)["n_bad"] == 0
    y[0, 0] = 1.1e-3 * rms
    assert tolerance(y, ref)["n_bad"] == 1


def test_tolerance_reports_nan():
    ref = torch.ones(2, 2, dtype=torch.float64)
    y = ref.clone().to(torch.bfloat16)
    y[0, 0] = float("nan")
    assert tolerance(y, ref)["nan"] is True


def flipped(toy, inp, y_ref):
    """An output that differs from the reference by the rounding of one h. Among the neurons within TIE_WINDOW
    of a rounding tie it takes the one whose flip moves an element farthest out of the tolerance, and returns
    (bf16 of the reference with that neuron rounded the other way, its token, its distance from the tie in
    bf16 steps, the move of that element in tolerances)."""
    rms = y_ref.pow(2).mean().sqrt()
    best = (0.0, None)
    for t in range(inp.M):
        for e, g in zip(inp.topk_ids[t].tolist(), inp.topk_weights[t].tolist()):
            h = F.silu(toy.gate[e].double() @ inp.x[t].double()) * (toy.up[e].double() @ inp.x[t].double())
            h_bf16 = h.float().to(torch.bfloat16).double()
            mantissa, exponent = torch.frexp(h.abs())
            step = torch.ldexp(torch.ones_like(mantissa), exponent - 8)
            position = mantissa * 256.0
            distance = ((position - torch.floor(position)) - 0.5).abs()
            move = toy.down[e].double() * (g * torch.sign(h - h_bf16) * step)[None, :]  # column j: the flip of neuron j
            ref = y_ref[t].float().to(torch.bfloat16).double()
            allowed = 2 * torch.pow(2.0, torch.floor(torch.log2(ref.abs().clamp_min(1e-30))) - 7) + 1e-3 * rms
            excess = (move.abs() / allowed[:, None]).amax(dim=0)
            excess[(distance >= TIE_WINDOW) | (h == h_bf16)] = 0.0
            j = int(excess.argmax())
            if float(excess[j]) > best[0]:
                best = (float(excess[j]), (t, y_ref[t] + move[:, j], float(distance[j])))
    t, row, distance = best[1]
    y = y_ref.clone()
    y[t] = row
    return y.float().to(torch.bfloat16), t, distance, best[0]


def test_explain_ties_finds_the_neuron_that_was_rounded_the_other_way(toy):
    inp = make_inputs(16, "zipf", toy, seed=5)
    args = (inp.x, inp.topk_ids, inp.topk_weights, toy.gate, toy.up, toy.down)
    y_ref = moe_ffn_reference(*args)
    y, token, distance, excess = flipped(toy, inp, y_ref)
    assert excess > 1.5 and tolerance(y, y_ref)["n_bad"] > 0  # the flip alone puts elements outside
    found = explain_ties(y, y_ref, *args, far=TIE_WINDOW)  # accept a flip anywhere in the window
    assert (found["tokens"], found["flips"], found["not_cleared"], found["explained"]) == (1, 1, 0, True)
    assert abs(found["farthest"] - distance) < 1e-9
    assert tolerance(y, found["y_ref"])["n_bad"] == 0
    untouched = [t for t in range(inp.M) if t != token]
    assert torch.equal(found["y_ref"][untouched], y_ref[untouched])
    # by the rule of the correctness claims a neuron this far from its tie is not accepted
    strict = explain_ties(y, y_ref, *args)
    assert distance > TIE_FAR and strict["flips"] == 1 and not strict["explained"]


def test_explain_ties_does_not_explain_an_error(toy):
    inp = make_inputs(16, "zipf", toy, seed=5)
    args = (inp.x, inp.topk_ids, inp.topk_weights, toy.gate, toy.up, toy.down)
    y_ref = moe_ffn_reference(*args)
    clean = explain_ties(y_ref.float().to(torch.bfloat16), y_ref, *args)
    assert (clean["tokens"], clean["flips"], clean["explained"]) == (0, 0, True)
    wrong = y_ref.clone()
    wrong[3] += 0.05 * y_ref.pow(2).mean().sqrt()  # 50 tolerances on every element of one token
    found = explain_ties(wrong.float().to(torch.bfloat16), y_ref, *args, far=TIE_WINDOW)
    assert (found["tokens"], found["not_cleared"], found["explained"]) == (1, 1, False)
