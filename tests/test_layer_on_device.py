"""These tests run the torch layer on the device and compare MoEFFN through the kernel with the
fp64 reference.

Every test here launches the kernel (marker `gpu`). A first run compiles the builds it uses, and
the guard compiles each of them once more to read its listing. FlyDSL keeps the builds in its
cache after that, but the guard's reading is repeated in every process.

A count above 0 in a tolerance check is not yet a kernel error. The reference rounds the
intermediate h to bf16 from fp64 and the kernel rounds it from fp32 sums, so an h that lies on a
rounding tie can go the other way and move a few elements of y. `judge` below accepts such
elements only where `zmoe.reference.explain_ties` explains every one of them, with the tolerance
unchanged. On system B on day 9 the DeepSeek-V3 call of this file had 7 such elements of
29,360,128. They were in 2 tokens and came from 2 neurons within 0.00003 bf16 steps
of their tie.
"""

import importlib
import importlib.util
import os
import shutil
import sys

import pytest
import torch

import zmoe
from zmoe import MoEFFN, mxfp4, workloads
from zmoe.reference import explain_ties

pytestmark = pytest.mark.gpu

DEVICE = "cuda"
SMALL = (128, 8, 256, 512)  # E, K, H, I: the small shape of the correctness matrix
# (tokens, grid): one launch up to 256 tokens, a plan launch and the compute launch above that
CALLS = [(1, None), (33, None), (33, 1), (33, 7), (33, 64), (33, 257),
         (300, None), (300, 7), (300, 257), (1024, None), (1024, 64)]  # fmt: skip

# A listing with a stale lane, as the miscompile detector finds it (tests/test_checks.py reads it line by line).
STALE = """\t.text
zmoe:
\ts_load_dwordx4 s[4:7], s[0:1], 0x10
\ts_mov_b32 s8, s4
\ts_mov_b32 s9, s5
\ts_mov_b32 s10, 0
\ts_mov_b32 s11, 0
\tv_writelane_b32 v40, s8, 0
\tv_writelane_b32 v40, s9, 1
\tv_writelane_b32 v40, s10, 2
\tv_writelane_b32 v40, s11, 3
\ts_mov_b32 s8, 0
\tv_readlane_b32 s12, v40, 3
\ts_and_b32 s13, s12, 0xffff
\ts_endpgm
.Lfunc_end0:
\t.size\tzmoe, .Lfunc_end0-zmoe
"""


@pytest.fixture(scope="module")
def weights():
    """name, format -> weights on the GPU, made once."""
    workloads.SHAPES["small"] = SMALL
    made = {}

    def get(name, weight_format):
        if (name, weight_format) not in made:
            made[name, weight_format] = workloads.make_weights(name, weight_format, seed=0, device=DEVICE)
        return made[name, weight_format]

    yield get
    del workloads.SHAPES["small"]


def layer_for(W, **kw):
    if W.weight_format == "bf16":
        return MoEFFN.from_weights(W.gate, W.up, W.down, top_k=W.K, backend="kernel", **kw)
    return MoEFFN.from_packed_mxfp4(*W.packed(), hidden_size=W.H, intermediate_size=W.I, num_experts=W.E,
                                    top_k=W.K, backend="kernel", **kw)  # fmt: skip


def judge(y, inp, mask=None):
    """`zmoe.tolerance` of y against the reference of the call, with `ok` added. Under `mask` the reference leaves
    out the routes to the experts that the mask disables. `ok` is true when there is no NaN and every element is
    inside the tolerance or explained as a rounding tie of h (`ties` then holds what `explain_ties` found)."""
    ids = inp.topk_ids
    if mask is not None:
        ids = torch.where(mask[ids.long()] != 0, ids, torch.full_like(ids, -1))
    args = (inp.x, ids, inp.topk_weights, inp.W.gate, inp.W.up, inp.W.down)
    ref = inp.reference() if mask is None else zmoe.moe_ffn_reference(*args)
    result = zmoe.tolerance(y, ref)
    result["ok"] = not result["nan"] and result["n_bad"] == 0
    if result["n_bad"] and not result["nan"]:
        ties = explain_ties(y, ref, *args)
        result["ties"] = {k: ties[k] for k in ("tokens", "flips", "farthest", "not_cleared", "explained")}
        result["ok"] = ties["explained"] and zmoe.tolerance(y, ties["y_ref"])["n_bad"] == 0
    return result


def same_bits(a, b):
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


@pytest.mark.parametrize("fast", [False, True])
@pytest.mark.parametrize("weight_format", ["bf16", "mxfp4"])
@pytest.mark.parametrize("shape", ["toy", "small"])
def test_the_kernel_is_inside_the_tolerance(weights, shape, weight_format, fast):
    W = weights(shape, weight_format)
    layer = layer_for(W, fast=fast)
    assert layer.backend == "kernel"
    wrong = []
    for M, grid in CALLS:
        for routing in ("uniform", "zipf"):
            inp = workloads.make_inputs(M, routing, W, seed=M)
            y = layer(inp.x, inp.topk_ids, inp.topk_weights, grid=grid)
            assert y.dtype == torch.bfloat16 and y.shape == (M, W.H)
            result = judge(y, inp)
            if not result["ok"] or result["cos"] <= 0.9999:
                wrong.append((M, grid, routing, result))
            if not same_bits(y, layer(inp.x, inp.topk_ids, inp.topk_weights, grid=grid)):  # two equal calls, equal bits
                wrong.append((M, grid, routing, "the second call returned other bits"))
    assert not wrong, wrong


def test_deepseek_v3_shape_at_4096_tokens():
    """DeepSeek-V3's layer (E 256, K 8, H 7168, I 2048) with MXFP4 weights that are packed once and read in
    place, at 4,096 tokens with balanced routing on the 128-row build. `make_weights` holds the bf16 values for
    the reference (22.5 GB) and the codes (6 GB), and `packed()` adds the copy the kernel reads (6 GB)."""
    if torch.cuda.mem_get_info()[0] < 48 * 2**30:
        pytest.skip("this test needs 48 GB of free memory on the GPU")
    W = workloads.make_weights("dsv3", "mxfp4", seed=0, device=DEVICE)
    layer = layer_for(W)
    inp = workloads.make_inputs(4096, "balanced", W, seed=0)
    y = layer(inp.x, inp.topk_ids, inp.topk_weights)
    result = judge(y, inp)
    assert result["ok"] and result["cos"] > 0.9999, result
    assert result["n_bad"] < 100, result  # a few elements on rounding ties, not a part of the output
    assert same_bits(y, layer(inp.x, inp.topk_ids, inp.topk_weights))
    del layer, inp, W, y
    torch.cuda.empty_cache()


def test_mask_out_and_deferred_checks(weights):
    W = weights("toy", "mxfp4")
    inp = workloads.make_inputs(64, "uniform", W, seed=1)
    mask = (torch.arange(W.E, device=DEVICE) % 2).to(torch.int32)
    layer = layer_for(W, check=False)
    out = torch.empty(64, W.H, dtype=torch.bfloat16, device=DEVICE)
    y = layer(inp.x.float(), inp.topk_ids.long(), inp.topk_weights, expert_mask=mask, out=out)
    layer.finish()
    assert y is out
    assert judge(out, inp, mask)["ok"]
    unmasked = layer(inp.x, inp.topk_ids, inp.topk_weights)
    layer.finish()
    assert judge(unmasked, inp)["ok"] and not same_bits(unmasked, out)  # the mask dropped routes

    # check=False: several launches, one finish(); check="next": a call is checked by the next one
    calls = [workloads.make_inputs(M, "zipf", W, seed=M) for M in (5, 64, 300)]
    for check in (False, "next"):
        layer = layer_for(W, check=check)
        ys = [layer(c.x, c.topk_ids, c.topk_weights) for c in calls]
        layer.finish()
        layer.finish()  # nothing is left to check: a second call changes nothing
        assert all(judge(y, c)["ok"] for y, c in zip(ys, calls)), check


def test_the_function_and_the_reference_backend_agree_with_the_kernel(weights):
    W = weights("toy", "bf16")
    inp = workloads.make_inputs(48, "zipf", W, seed=2)
    y = zmoe.moe_ffn(inp.x, inp.topk_ids, inp.topk_weights, W.gate, W.up, W.down, backend="kernel")
    y_ref = zmoe.moe_ffn(inp.x, inp.topk_ids, inp.topk_weights, W.gate, W.up, W.down, backend="reference")
    assert judge(y, inp)["ok"]
    assert zmoe.tolerance(y_ref, inp.reference())["max_abs"] == 0.0
    y_auto = zmoe.moe_ffn(inp.x, inp.topk_ids, inp.topk_weights, W.gate, W.up, W.down)  # auto: the kernel here
    assert same_bits(y, y_auto)
    zmoe.functional.clear_cache()


def test_release_weights_frees_the_layers_copy(weights):
    W = weights("toy", "bf16")
    inp = workloads.make_inputs(16, "uniform", W, seed=3)
    layer = MoEFFN.from_weights(W.gate.clone(), W.up.clone(), W.down.clone(), top_k=W.K, backend="kernel")
    with pytest.raises(RuntimeError, match="call the layer once first"):
        layer.release_weights()
    y = layer(inp.x, inp.topk_ids, inp.topk_weights)
    held = sum(t.numel() * t.element_size() for t in (layer.gate, layer.up, layer.down))
    before = torch.cuda.memory_allocated()
    layer.release_weights()
    assert layer.gate is None and layer.up is None and layer.down is None and not layer.state_dict()
    assert before - torch.cuda.memory_allocated() >= held  # the three tensors are gone: the kernel has its own copy
    assert same_bits(layer(inp.x, inp.topk_ids, inp.topk_weights), y)
    assert layer.backend == "kernel"


def test_two_layers_on_one_gpu_take_turns(weights):
    first, second = weights("toy", "bf16"), weights("small", "mxfp4")
    a, b = layer_for(first), layer_for(second, check="next")
    for M in (4, 40, 300, 4):
        for layer, W in ((a, first), (b, second), (a, first)):
            inp = workloads.make_inputs(M, "uniform", W, seed=M + 7)
            y = layer(inp.x, inp.topk_ids, inp.topk_weights)
            layer.finish()
            assert judge(y, inp)["ok"], (M, W.shape)


def test_the_layer_follows_its_weights(weights):
    """A layer made on the CPU runs the reference and, once moved to the GPU, the kernel. A module made by the
    constructor holds zeros until `load_state_dict` fills it, and the kernel then gets the new weights."""
    W = weights("toy", "bf16")
    inp = workloads.make_inputs(40, "uniform", W, seed=6)
    layer = MoEFFN.from_weights(W.gate.cpu(), W.up.cpu(), W.down.cpu(), top_k=W.K)
    with pytest.warns(UserWarning, match="the device is cpu, not a GPU"):
        assert layer.backend == "reference"
    layer.to(DEVICE)
    assert layer.backend == "kernel"
    y = layer(inp.x, inp.topk_ids, inp.topk_weights)
    assert judge(y, inp)["ok"]

    bare = MoEFFN(W.H, W.I, W.E, W.K, backend="kernel").to(DEVICE)
    assert not bare(inp.x, inp.topk_ids, inp.topk_weights).any()  # weights of zeros give zeros
    bare.load_state_dict(layer.state_dict())
    assert same_bits(bare(inp.x, inp.topk_ids, inp.topk_weights), y)


def test_calls_under_inference_mode_and_with_an_arena(weights):
    """A layer whose first call is made under `torch.inference_mode()` goes on outside of it. The kernel's op
    keeps work buffers that it updates in place, so the layer runs it with inference mode switched off. A mask
    made in inference mode has no version counter. The layer hands the kernel a copy of it at every call, so
    a mask changed in place is read again. `alloc` gives the kernel its work buffers."""
    W = weights("toy", "mxfp4")
    taken = []

    def alloc(nbytes):
        taken.append(nbytes)
        return torch.empty(nbytes, dtype=torch.uint8, device=DEVICE)

    layer = layer_for(W, alloc=alloc)
    inp = workloads.make_inputs(64, "uniform", W, seed=8)
    with torch.inference_mode():
        mask = torch.arange(W.E, device=DEVICE) % 3 != 0
        first = mask.clone()
        x = inp.x.clone()
        y = layer(x, inp.topk_ids, inp.topk_weights, expert_mask=mask)  # the first call: the buffers are made here
        again = layer(x, inp.topk_ids, inp.topk_weights, expert_mask=mask)
        mask[:] = True
        y_all = layer(x, inp.topk_ids, inp.topk_weights, expert_mask=mask)
        layer.finish()
    assert x.is_inference() and first.is_inference() and not y.is_inference()
    assert judge(y, inp, first)["ok"] and same_bits(y, again)
    assert judge(y_all, inp)["ok"] and not same_bits(y_all, y)
    assert taken and min(taken) > 0
    # outside inference mode: the mask that was made in it, a mask made here, no mask, and a larger call
    assert same_bits(layer(inp.x, inp.topk_ids, inp.topk_weights, expert_mask=first), y)
    assert same_bits(layer(inp.x, inp.topk_ids, inp.topk_weights, expert_mask=first.clone().to(torch.int32)), y)
    assert same_bits(layer(inp.x, inp.topk_ids, inp.topk_weights), y_all)
    more = workloads.make_inputs(300, "zipf", W, seed=8)
    assert judge(layer(more.x, more.topk_ids, more.topk_weights, expert_mask=first), more, first)["ok"]


def test_errors_name_the_constraint(weights):
    W = weights("toy", "bf16")
    layer = layer_for(W)
    inp = workloads.make_inputs(8, "uniform", W, seed=4)
    x, ids, w = inp.x, inp.topk_ids, inp.topk_weights
    with pytest.raises(RuntimeError, match="inference only"):
        layer(x.float().requires_grad_(), ids, w)
    with pytest.raises(RuntimeError, match="inference only"):
        layer(x, ids, w.clone().requires_grad_())
    for args, kwargs, message in (
        ((x[:, :-1], ids, w), {}, rf"x must be a float tensor \[M, {W.H}\]"),
        ((x, ids[:, :-1], w), {}, rf"topk_ids must be an integer tensor \[8, {W.K}\]"),
        ((x, ids.float(), w), {}, "topk_ids must be an integer tensor"),
        ((x, ids, w[:-1]), {}, rf"topk_weights must be a float tensor \[8, {W.K}\]"),
        ((x, ids, w), {"grid": 0}, "grid must be None or a number of workgroups, 1 or more"),
        ((x, ids, w), {"expert_mask": torch.ones(W.E + 1, dtype=torch.int32, device=DEVICE)}, rf"expert_mask must be \[{W.E}\]"),
        ((x, ids, w), {"out": torch.empty(8, W.H, device=DEVICE)}, "out must be a contiguous bf16 tensor"),
        ((x.cpu(), ids, w), {}, "every tensor of a call must be on the device of the weights"),
    ):  # fmt: skip
        with pytest.raises(ValueError, match=message):
            layer(*args, **kwargs)
    with pytest.raises(ValueError, match="multiples of 128 for mxfp4 weights"):
        MoEFFN(192, 256, 8, 2, weight_format="mxfp4", backend="kernel")
    assert judge(layer(x, ids, w), inp)["ok"]  # the layer still runs after the refused calls


def test_the_guard_reads_every_build_and_finds_them_clean(weights, monkeypatch):
    """The default builds read clean at the pinned compiler, so calls on the direct plan and on the sorter plan
    run with the guard in place. The switch that writes a listing keeps the check compile out of FlyDSL's disk
    cache, so every build is read in every process and no verdict is "cached"."""
    monkeypatch.delenv("ZMOE_SKIP_CHECKS", raising=False)
    from zmoe.kernel.checks import guard

    guard.install()
    guard.install()  # a second call changes nothing
    assert guard.installed()
    for weight_format in ("bf16", "mxfp4"):
        W = weights("toy", weight_format)
        layer = layer_for(W)
        for M in (8, 300):
            inp = workloads.make_inputs(M, "uniform", W, seed=4)
            assert judge(layer(inp.x, inp.topk_ids, inp.topk_weights), inp)["ok"]
    found = {key: {k: v[k] for k in ("verdict", "listings", "functions", "seconds")} for key, v in guard.verdicts.items()}
    assert found and all(v["verdict"] == "clean" for v in found.values()), found
    # three listings per build: the compute kernel and two plan kernels, one function each. In a 64-row build of
    # fast=True the lock sorter and the plan tail share a listing, which makes four functions.
    assert all(v["listings"] == 3 and v["functions"] in (3, 4) and v["seconds"] > 0 for v in found.values()), found


def test_a_flagged_build_is_refused_before_its_launch(weights, monkeypatch, tmp_path):
    """The guard on the real kernel module, with a listing that the detector flags. The build is an ordinary one
    and is compiled only for the check. In place of its compute kernel's listing the guard is handed a made-up
    one with a stale lane, so the verdict is FLAGGED and the layer must raise before anything is launched."""
    monkeypatch.delenv("ZMOE_SKIP_CHECKS", raising=False)
    from zmoe.kernel.checks import guard

    guard.install()
    from zmoe.kernel import zmoe as kernel

    stale = tmp_path / "stale.s"
    stale.write_text(STALE)
    read, run, launches = guard.read_listing, kernel._run, []
    monkeypatch.setattr(guard, "read_listing", lambda path, fp4=False: read(str(stale) if guard.kernels_in(path)[0] else path, fp4))
    monkeypatch.setattr(kernel, "_run", lambda *a, **kw: launches.append(a[0]) or run(*a, **kw))
    W = weights("toy", "bf16")
    inp = workloads.make_inputs(8, "uniform", W, seed=5)
    # three routes per token: a configuration that no other test builds, so the verdict stays this test's own
    ids, w = inp.topk_ids[:, :3].contiguous(), inp.topk_weights[:, :3].contiguous()
    layer = MoEFFN.from_weights(W.gate, W.up, W.down, top_k=3, backend="kernel")
    try:
        for _ in range(2):  # at the first request and at every later one
            with pytest.raises(RuntimeError, match="is flagged and is not launched") as e:
                layer(inp.x, ids, w)
            assert "miscompile detector, line 14" in str(e.value)
        assert launches == []
        flagged = [key for key, v in guard.verdicts.items() if v["verdict"] == "FLAGGED"]
        assert len(flagged) == 1 and "K=3" in flagged[0]
    finally:
        for key in [key for key, v in guard.verdicts.items() if v["verdict"] == "FLAGGED"]:
            shutil.rmtree(guard.verdicts.pop(key)["dir"], ignore_errors=True)


# --------------------------------------------------------- pack_mxfp4 against FlyDSL's own helpers
def flydsl_test_module(relative):
    """A module of the test tree of the FlyDSL checkout that provides `kernels`, loaded by path."""
    root = os.path.dirname(os.path.dirname(os.path.abspath(importlib.import_module("kernels").__file__)))
    spec = importlib.util.spec_from_file_location("flydsl_" + os.path.basename(relative)[:-3], os.path.join(root, relative))
    module = sys.modules[spec.name] = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(
    "device, E, I, H",
    [
        ("cpu", 16, 256, 256),  # the toy shape
        ("cuda", 16, 256, 256),
        ("cpu", 3, 128, 384),  # scales that need padding
        ("cuda", 3, 128, 384),
        ("cuda", 1, 2048, 7168),  # one expert of DeepSeek-V3
    ],
)
def test_pack_mxfp4_is_byte_equal_to_flydsl(device, E, I, H):  # noqa: E741
    codec = flydsl_test_module("tests/kernels/utils/gemm_common_utils.py")
    shuffle_weight = flydsl_test_module("tests/utils.py").shuffle_weight
    g = torch.Generator(device=device).manual_seed(0)
    gate, up = (torch.randn(E, I, H, generator=g, device=device) / H**0.5 for _ in range(2))
    down = torch.randn(E, H, I, generator=g, device=device) / I**0.5
    down[0, 0, :32] = 0.0  # a block of zeros
    down[0, 1, :32] = torch.tensor([4.0, 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, -0.25] * 4, device=device)  # ties
    w1, s1, w2, s2 = zmoe.pack_mxfp4(gate, up, down)
    for codes, scales, logical in ((w1, s1, torch.cat([gate, up], dim=1).reshape(E * 2 * I, H)), (w2, s2, down.reshape(E * H, I))):
        blocks = logical.reshape(-1, 32).float()
        scale_bytes = codec.f32_to_e8m0(blocks.abs().amax(dim=1) / 4.0)
        code_bytes = codec.f32_to_mxfp4(blocks / codec.e8m0_to_f32(scale_bytes).view(-1, 1))
        rows = logical.shape[0]
        theirs_codes = shuffle_weight(code_bytes.view(torch.uint8).reshape(rows, -1).contiguous()).view(torch.uint8)
        logical_scales = scale_bytes.view(torch.uint8).reshape(rows, -1).contiguous()
        theirs_scales = codec.e8m0_shuffle(logical_scales).view(torch.uint8)
        assert torch.equal(codes, theirs_codes)
        # FlyDSL leaves the padding of the scales uninitialized; here it is zero: compare the data bytes
        data = mxfp4.shuffle_scales(torch.ones_like(logical_scales)) == 1
        assert scales.shape == theirs_scales.shape and int(data.sum()) == logical_scales.numel()
        assert torch.equal(scales[data], theirs_scales[data]) and not scales[~data].any()
        values = codec.mxfp4_to_f32(code_bytes.view(torch.uint8)).view(rows, -1, 32) * codec.e8m0_to_f32(scale_bytes).view(rows, -1, 1)
        assert torch.equal(mxfp4.dequantize(*mxfp4.quantize(logical)), values.view(rows, -1))
