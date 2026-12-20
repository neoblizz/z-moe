"""Tests of MoEFFN on the CPU. They cover the reference backend, the errors,
and the wiring to the kernel's op."""

import subprocess
import sys
import types
import warnings
from pathlib import Path

import pytest
import torch

import zmoe
from zmoe import MoEFFN, moe_ffn_reference, tolerance
from zmoe.workloads import make_inputs


def reference_bf16(inp, W, **kw):
    y = moe_ffn_reference(inp.x, inp.topk_ids, inp.topk_weights, W.gate, W.up, W.down, **kw)
    return y.float().to(torch.bfloat16)


def layer_of(W, **kw):
    kw.setdefault("backend", "reference")
    return MoEFFN.from_weights(W.gate, W.up, W.down, top_k=W.K, **kw)


def test_importing_zmoe_does_not_import_flydsl():
    code = "import sys, zmoe; assert 'flydsl' not in sys.modules and 'kernels' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True, cwd=Path(__file__).resolve().parent.parent)


def test_the_reference_backend_returns_the_reference(toy):
    inp = make_inputs(32, "uniform", toy, seed=0)
    layer = layer_of(toy)
    y = layer(inp.x, inp.topk_ids, inp.topk_weights)
    assert y.dtype == torch.bfloat16 and y.shape == (32, toy.H)
    assert torch.equal(y, reference_bf16(inp, toy))
    assert layer.backend == "reference"
    assert tolerance(y, inp.reference())["max_abs"] == 0.0


def test_weights_are_buffers_and_used_in_place(toy):
    layer = layer_of(toy)
    assert list(layer.parameters()) == []
    assert set(layer.state_dict()) == {"gate", "up", "down"}
    assert layer.gate.data_ptr() == toy.gate.data_ptr() and layer.down.data_ptr() == toy.down.data_ptr()
    cast = MoEFFN.from_weights(toy.gate.float(), toy.up.float(), toy.down.float(), top_k=toy.K, backend="reference")
    assert cast.gate.dtype == torch.bfloat16 and torch.equal(cast.gate, toy.gate)


def test_parameters_become_plain_buffers(toy):
    inp = make_inputs(4, "uniform", toy, seed=1)
    parameters = [torch.nn.Parameter(w.clone()) for w in (toy.gate, toy.up, toy.down)]
    layer = MoEFFN.from_weights(*parameters, top_k=toy.K, backend="reference")
    assert not layer.gate.requires_grad and layer.gate.data_ptr() == parameters[0].data_ptr()
    with torch.no_grad():
        assert torch.equal(layer(inp.x, inp.topk_ids, inp.topk_weights), reference_bf16(inp, toy))
    packed = MoEFFN.from_weights(*parameters, top_k=toy.K, weight_format="mxfp4", backend="reference")
    assert packed.w1.dtype == torch.uint8 and not packed.w1.requires_grad


def test_inputs_of_other_types_are_converted(toy):
    inp = make_inputs(9, "zipf", toy, seed=1)
    layer = layer_of(toy)
    y = layer(inp.x, inp.topk_ids, inp.topk_weights)
    assert torch.equal(layer(inp.x.float(), inp.topk_ids.long(), inp.topk_weights.double()), y)
    assert torch.equal(layer(inp.x.t().contiguous().t(), inp.topk_ids, inp.topk_weights), y)  # not contiguous


def test_out_mask_and_empty_call(toy):
    inp = make_inputs(16, "uniform", toy, seed=2)
    layer = layer_of(toy)
    out = torch.empty(16, toy.H, dtype=torch.bfloat16)
    assert layer(inp.x, inp.topk_ids, inp.topk_weights, out=out) is out
    assert torch.equal(out, reference_bf16(inp, toy))
    mask = torch.arange(toy.E) % 3 != 0
    for m in (mask, mask.to(torch.int32)):
        y = layer(inp.x, inp.topk_ids, inp.topk_weights, expert_mask=m)
        assert torch.equal(y, reference_bf16(inp, toy, expert_mask=mask))
    empty = layer(inp.x[:0], inp.topk_ids[:0], inp.topk_weights[:0])
    assert empty.shape == (0, toy.H) and empty.dtype == torch.bfloat16


def test_a_bare_module_is_filled_by_load_state_dict(toy):
    inp = make_inputs(8, "uniform", toy, seed=3)
    bare = MoEFFN(toy.H, toy.I, toy.E, toy.K, backend="reference")
    assert not bare(inp.x, inp.topk_ids, inp.topk_weights).any()  # zeros until it is loaded
    bare.load_state_dict(layer_of(toy).state_dict())
    assert torch.equal(bare(inp.x, inp.topk_ids, inp.topk_weights), reference_bf16(inp, toy))


def test_mxfp4_weights(toy, toy_mxfp4):
    inp = make_inputs(16, "uniform", toy_mxfp4, seed=4)
    W = toy_mxfp4
    packed = W.packed()
    layer = MoEFFN.from_packed_mxfp4(*packed, hidden_size=W.H, intermediate_size=W.I, num_experts=W.E, top_k=W.K, backend="reference")
    assert all(getattr(layer, n).data_ptr() == t.data_ptr() for n, t in zip(("w1", "s1", "w2", "s2"), packed))
    assert set(layer.state_dict()) == {"w1", "s1", "w2", "s2"} and layer.weight_format == "mxfp4"
    assert torch.equal(layer(inp.x, inp.topk_ids, inp.topk_weights), reference_bf16(inp, W))
    # from float weights: quantized first, so the layer computes with the quantized values
    quantized = layer_of(toy, weight_format="mxfp4")
    gate, up, down = zmoe.unpack_mxfp4(quantized.w1, quantized.s1, quantized.w2, quantized.s2,
                                       hidden_size=toy.H, intermediate_size=toy.I, num_experts=toy.E)  # fmt: skip
    y_ref = moe_ffn_reference(inp.x, inp.topk_ids, inp.topk_weights, gate, up, down).float().to(torch.bfloat16)
    assert torch.equal(quantized(inp.x, inp.topk_ids, inp.topk_weights), y_ref)
    bare = MoEFFN(W.H, W.I, W.E, W.K, weight_format="mxfp4", backend="reference")
    bare.load_state_dict(layer.state_dict())
    assert torch.equal(bare(inp.x, inp.topk_ids, inp.topk_weights), reference_bf16(inp, W))


def test_a_weight_changed_in_place_is_followed(toy):
    inp = make_inputs(8, "uniform", toy, seed=5)
    layer = MoEFFN.from_weights(toy.gate.clone(), toy.up.clone(), toy.down.clone(), top_k=toy.K, backend="reference")
    before = layer(inp.x, inp.topk_ids, inp.topk_weights)
    layer.down.mul_(2)
    after = layer(inp.x, inp.topk_ids, inp.topk_weights)
    assert torch.equal(after.float(), 2 * before.float())


def test_weights_made_in_inference_mode(toy):
    inp = make_inputs(8, "uniform", toy, seed=5)
    with torch.inference_mode():
        gate, up, down = toy.gate.clone(), toy.up.clone(), toy.down.clone()
        layer = MoEFFN.from_weights(gate, up, down, top_k=toy.K, backend="reference")
        y = layer(inp.x, inp.topk_ids, inp.topk_weights)
        y_function = zmoe.moe_ffn(inp.x, inp.topk_ids, inp.topk_weights, gate, up, down, backend="reference")
    assert torch.equal(y, reference_bf16(inp, toy)) and torch.equal(y_function, y)
    zmoe.functional.clear_cache()


@pytest.mark.parametrize(
    "kwargs, message",
    [
        (dict(hidden_size=100), "multiples of 64"),
        (dict(intermediate_size=96), "multiples of 64"),
        (dict(hidden_size=192, weight_format="mxfp4"), "multiples of 128"),
        (dict(top_k=0), "top_k between 1 and 127"),
        (dict(top_k=128), "top_k between 1 and 127"),
        (dict(num_experts=0), "num_experts must be at least 1"),
        (dict(hidden_size=2**15, intermediate_size=2**14), "below 2 GiB"),
        (dict(weight_format="fp8"), "weight_format must be"),
        (dict(backend="gpu"), "backend must be"),
        (dict(check="later"), "check must be"),
        (dict(share_n=0), "share_n must be between 1 and 16"),
        (dict(share_n=17), "share_n must be between 1 and 16"),
        (dict(config={"BM": 32}), "config cannot set"),
    ],
)
def test_constructor_errors_name_the_constraint(kwargs, message):
    args = dict(hidden_size=128, intermediate_size=128, num_experts=4, top_k=2)
    args.update(kwargs)
    with pytest.raises(ValueError, match=message):
        MoEFFN(**args)


def test_weight_shape_errors(toy, toy_mxfp4):
    with pytest.raises(ValueError, match=r"\[E, I, H\]"):
        MoEFFN.from_weights(toy.gate, toy.up, toy.down[:8], top_k=4)  # down has another E
    with pytest.raises(ValueError, match=r"\[E, I, H\]"):
        MoEFFN.from_weights(toy.gate[:, :128], toy.up, toy.down, top_k=4)
    W, (w1, s1, w2, s2) = toy_mxfp4, toy_mxfp4.packed()
    sizes = dict(hidden_size=W.H, intermediate_size=W.I, num_experts=W.E, top_k=W.K)
    with pytest.raises(ValueError, match="w1 must hold"):
        MoEFFN.from_packed_mxfp4(w1[:-16], s1, w2, s2, **sizes)
    with pytest.raises(ValueError, match="s2 must hold at least"):
        MoEFFN.from_packed_mxfp4(w1, s1, w2, s2[:-32], **sizes)
    with pytest.raises(ValueError, match="contiguous uint8"):
        MoEFFN.from_packed_mxfp4(w1.float(), s1, w2, s2, **sizes)


def test_call_errors_name_the_constraint(toy):
    inp = make_inputs(8, "uniform", toy, seed=6)
    layer = layer_of(toy)
    x, ids, w = inp.x, inp.topk_ids, inp.topk_weights
    bad_calls = [
        ((x[:, :128], ids, w), {}, r"x must be a float tensor \[M, 256\]"),
        ((x.long(), ids, w), {}, "x must be a float tensor"),
        ((x, ids[:, :3], w), {}, r"topk_ids must be an integer tensor \[8, 4\]"),
        ((x, ids.float(), w), {}, "topk_ids must be an integer tensor"),
        ((x, ids, w[:4]), {}, r"topk_weights must be a float tensor \[8, 4\]"),
        ((x, ids, w), dict(grid=0), "grid must be None or"),
        ((x, ids, w), dict(grid=2.5), "grid must be None or"),
        ((x, ids, w), dict(expert_mask=torch.ones(3)), r"expert_mask must be \[16\]"),
        ((x, ids, w), dict(out=torch.empty(8, 256)), "out must be a contiguous bf16 tensor"),
        ((x, ids, w), dict(out=torch.empty(4, 256, dtype=torch.bfloat16)), "out must be a contiguous bf16 tensor"),
    ]
    for args, kwargs, message in bad_calls:
        with pytest.raises(ValueError, match=message):
            layer(*args, **kwargs)


def test_inference_only(toy):
    inp = make_inputs(4, "uniform", toy, seed=7)
    layer = layer_of(toy)
    x = inp.x.float().requires_grad_()
    with pytest.raises(RuntimeError, match="inference only"):
        layer(x, inp.topk_ids, inp.topk_weights)
    with torch.no_grad():
        y = layer(x, inp.topk_ids, inp.topk_weights)
    assert not y.requires_grad and not layer(inp.x, inp.topk_ids, inp.topk_weights).requires_grad


def test_repr(toy):
    layer = layer_of(toy)
    assert repr(layer) == ("MoEFFN(hidden_size=256, intermediate_size=256, num_experts=16, top_k=4, "
                           "weight_format='bf16', backend='reference')")  # fmt: skip
    assert "fast=True" in repr(layer_of(toy, fast=True))
    assert "backend='auto'" in repr(layer_of(toy, backend="auto"))  # not resolved before the first call


def test_release_weights_needs_the_kernel(toy):
    with pytest.raises(RuntimeError, match="release_weights"):
        layer_of(toy).release_weights()


# ----------------------------------------------------------------------- where no kernel can run
needs_no_kernel = pytest.mark.skipif(zmoe.kernel_available()[0], reason="this machine can run the kernel")


@needs_no_kernel
def test_auto_falls_back_with_one_warning_that_names_the_reason(toy):
    inp = make_inputs(4, "uniform", toy, seed=8)
    reason = zmoe.kernel_available()[1]
    assert reason
    layer = layer_of(toy, backend="auto")
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        y = layer(inp.x, inp.topk_ids, inp.topk_weights)
        layer(inp.x, inp.topk_ids, inp.topk_weights)
        assert layer.backend == "reference"
    assert len(caught) == 1 and reason in str(caught[0].message)
    assert torch.equal(y, reference_bf16(inp, toy))


@needs_no_kernel
def test_backend_kernel_raises_the_reason(toy):
    inp = make_inputs(4, "uniform", toy, seed=8)
    layer = layer_of(toy, backend="kernel")
    with pytest.raises(RuntimeError, match="cannot run here") as error:
        layer(inp.x, inp.topk_ids, inp.topk_weights)
    assert zmoe.kernel_available()[1] in str(error.value)


def test_kernel_available_answers_without_importing_flydsl():
    available, reason = zmoe.kernel_available()
    assert isinstance(available, bool) and (reason == "") == available
    assert zmoe.kernel_available("cpu")[0] is False


def test_kernel_available_names_what_is_missing(monkeypatch, tmp_path):
    """The probe on machines this test does not have. The GPU queries and the package lookup are stand-ins."""
    from zmoe import backend

    def machine(arch, packages):
        properties = types.SimpleNamespace(**({"gcnArchName": arch} if arch else {}))
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
        monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
        monkeypatch.setattr(torch.cuda, "get_device_properties", lambda index: properties)
        monkeypatch.setattr(torch.cuda, "get_device_name", lambda index: "some GPU")
        found = {name: types.SimpleNamespace(submodule_search_locations=[str(where)]) for name, where in packages.items()}
        monkeypatch.setattr(backend.importlib.util, "find_spec", lambda name: found.get(name))
        backend._probe.cache_clear()
        return backend.kernel_available()

    checkout = tmp_path / "kernels"
    for folder, file in backend.FLYDSL_FILES:
        (checkout / folder).mkdir(parents=True, exist_ok=True)
        (checkout / folder / file).touch()
    try:
        assert machine(None, {}) == (False, "GPU 0 is some GPU (not an AMD GPU under ROCm); the kernel is written for gfx950")
        assert machine("gfx942:sramecc+:xnack-", {})[1] == "GPU 0 is some GPU (gfx942); the kernel is written for gfx950"
        assert machine("gfx950:sramecc+:xnack-", {})[1] == "the flydsl package is not installed"
        assert "source checkout on PYTHONPATH" in machine("gfx950", {"flydsl": tmp_path})[1]
        assert "source checkout on PYTHONPATH" in machine("gfx950", {"flydsl": tmp_path, "kernels": tmp_path})[1]
        assert machine("gfx950:sramecc+:xnack-", {"flydsl": tmp_path, "kernels": checkout}) == (True, "")
        assert backend.kernel_available("cuda:3") == (False, "torch sees no GPU 3")
        assert backend.kernel_available("cpu") == (False, "the device is cpu, not a GPU")
    finally:
        backend._probe.cache_clear()


# ------------------------------------------------- the wiring to the kernel's op, with a stand-in op
class StandInOp:
    """Takes what `zmoe.kernel.op.ZMoeOp` takes and answers with the reference."""

    made = []

    def __init__(self, **kw):
        self.kw, self.calls, self.finished = kw, [], 0
        StandInOp.made.append(self)

    def __call__(self, x, topk_ids, topk_w, g=None, y=None, expert_mask=None):
        self.calls.append(dict(x=x, g=g, y=y, expert_mask=expert_mask))
        gate, up, down = self.kw["weights"]
        ref = moe_ffn_reference(x, topk_ids, topk_w, gate, up, down, expert_mask=expert_mask).float().to(torch.bfloat16)
        return ref if y is None else y.copy_(ref)

    def finish(self):
        self.finished += 1


@pytest.fixture
def stand_in(monkeypatch):
    StandInOp.made = []
    monkeypatch.setattr(zmoe.backend, "kernel_available", lambda device=None: (True, ""))
    monkeypatch.setattr(zmoe.backend, "kernel_op", lambda H, I, E, K, **kw: StandInOp(sizes=(H, I, E, K), **kw))  # noqa: E741
    return StandInOp


def test_the_kernel_backend_passes_the_call_on(toy, stand_in):
    inp = make_inputs(8, "uniform", toy, seed=9)
    layer = MoEFFN.from_weights(toy.gate.clone(), toy.up.clone(), toy.down.clone(), top_k=toy.K,
                                fast=True, check="next", share_n=2, config={"deadline_s": 1.0})  # fmt: skip
    assert layer.backend == "kernel" and stand_in.made == []  # the op is built at the first call
    out = torch.empty(8, toy.H, dtype=torch.bfloat16)
    mask = torch.ones(toy.E, dtype=torch.bool)
    y = layer(inp.x.float(), inp.topk_ids, inp.topk_weights, grid=7, out=out, expert_mask=mask)
    (op,) = stand_in.made
    assert op.kw["sizes"] == (toy.H, toy.I, toy.E, toy.K)
    assert (op.kw["fast"], op.kw["check"], op.kw["share_n"], op.kw["config"]) == (True, "next", 2, {"deadline_s": 1.0})
    call = op.calls[0]
    assert y is out and call["y"] is out and call["g"] == 7
    assert call["x"].dtype == torch.bfloat16 and call["x"].is_contiguous()
    assert call["expert_mask"].dtype == torch.int32
    assert torch.equal(y, reference_bf16(inp, toy))
    layer(inp.x, inp.topk_ids, inp.topk_weights)
    assert len(stand_in.made) == 1 and op.calls[1]["g"] is None  # one op, kept
    layer.finish()
    assert op.finished == 1


def test_the_kernel_backend_builds_a_new_op_when_the_weights_change(toy, stand_in):
    inp = make_inputs(8, "uniform", toy, seed=10)
    layer = MoEFFN.from_weights(toy.gate.clone(), toy.up.clone(), toy.down.clone(), top_k=toy.K)
    before = layer(inp.x, inp.topk_ids, inp.topk_weights)
    layer.down.mul_(2)
    after = layer(inp.x, inp.topk_ids, inp.topk_weights)
    assert len(stand_in.made) == 2 and stand_in.made[0].finished == 1  # the old op is checked before it goes
    assert torch.equal(after.float(), 2 * before.float())


def test_release_weights_after_the_first_call(toy, stand_in):
    inp = make_inputs(8, "uniform", toy, seed=11)
    layer = MoEFFN.from_weights(toy.gate.clone(), toy.up.clone(), toy.down.clone(), top_k=toy.K)
    with pytest.raises(RuntimeError, match="call the layer once first"):
        layer.release_weights()
    y = layer(inp.x, inp.topk_ids, inp.topk_weights)
    layer.release_weights()
    assert layer.gate is None and layer.state_dict() == {} and layer.backend == "kernel"
    assert torch.equal(layer(inp.x, inp.topk_ids, inp.topk_weights), y)  # the op still has its weights
    assert len(stand_in.made) == 1


def test_the_kernel_runs_with_inference_mode_off(toy, stand_in, monkeypatch):
    """The kernel's op keeps buffers that it updates in place and keys a mask on its version counter. A tensor
    made in inference mode allows neither, so the layer calls the op with that mode off and copies such a mask."""
    inp = make_inputs(8, "uniform", toy, seed=12)
    layer = MoEFFN.from_weights(toy.gate.clone(), toy.up.clone(), toy.down.clone(), top_k=toy.K)
    seen, call = [], StandInOp.__call__

    def recording(self, *args, **kw):
        seen.append((torch.is_inference_mode_enabled(), kw["expert_mask"]))
        return call(self, *args, **kw)

    monkeypatch.setattr(StandInOp, "__call__", recording)
    with torch.inference_mode():
        mask = torch.ones(toy.E, dtype=torch.int32)
        mask[1] = 0
        y = layer(inp.x.clone(), inp.topk_ids, inp.topk_weights, expert_mask=mask)
        layer.finish()
    assert mask.is_inference() and not y.is_inference()
    assert seen[0][0] is False and not seen[0][1].is_inference() and torch.equal(seen[0][1], mask)
    outside = layer(inp.x, inp.topk_ids, inp.topk_weights, expert_mask=mask)  # the same mask in a call outside
    assert not seen[1][1].is_inference() and seen[1][1] is not seen[0][1] and torch.equal(outside, y)
    assert torch.equal(y, reference_bf16(inp, toy, expert_mask=mask))


def test_packed_weights_go_to_the_kernel_as_they_are(toy_mxfp4, stand_in):
    W, packed = toy_mxfp4, toy_mxfp4.packed()
    layer = MoEFFN.from_packed_mxfp4(*packed, hidden_size=W.H, intermediate_size=W.I, num_experts=W.E, top_k=W.K)
    layer._kernel_op()
    (op,) = stand_in.made
    assert "weights" not in op.kw and all(a is b for a, b in zip(op.kw["packed"], packed))
    with pytest.raises(RuntimeError, match="release_weights"):
        layer.release_weights()


def test_a_run_that_skipped_the_device_tests_says_so(request):
    """tests/conftest.py writes one line at the end of a run that could not launch the kernel."""
    here = str(Path(__file__).resolve().parent / "conftest.py")
    (tiers,) = [p for p in request.config.pluginmanager.get_plugins() if getattr(p, "__file__", None) == here]
    lines = []
    skipped = [types.SimpleNamespace(longrepr=("tests/kernel/a.py", 3, f"Skipped: {tiers.NO_KERNEL}: torch sees no GPU")),
               types.SimpleNamespace(longrepr=("tests/b.py", 9, "Skipped: another reason"))]  # fmt: skip
    reporter = types.SimpleNamespace(stats={"skipped": skipped, "passed": []}, write_line=lines.append)
    tiers.pytest_terminal_summary(reporter)
    assert lines == ["zmoe: 1 tests or test files of the kernel were skipped, because the kernel cannot run here: torch sees no GPU"]
    reporter.stats = {"skipped": skipped[1:]}
    tiers.pytest_terminal_summary(reporter)
    assert len(lines) == 1  # nothing to say about other skips
