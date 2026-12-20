[Z-MoE](../README.md) / [Documentation](README.md) / 5. Using Z-MoE from PyTorch

# 5. Using Z-MoE from PyTorch

This chapter shows how to install Z-MoE and how to call it from PyTorch. The layer is a single torch module that takes three lines to use. The first call compiles a build of the kernel and reads the build's instructions before anything is launched. After that, a call of up to 256 tokens takes one launch and a larger call takes two. The code is in [zmoe/nn.py](../zmoe/nn.py) and [zmoe/backend.py](../zmoe/backend.py), and the four scripts in [examples/](../examples/) are runnable versions of what is described here.

The program output, the first-call times and the counts that we report from the device in this chapter were obtained on system B on day 9. That was the first day of the release check, in which we ran the scripts and tests from the published tree. Systems A and B and held timing are defined in [1. The Problem](01-the-problem.md#terms-and-conventions) and in the [Glossary](glossary.md#measurement).

## Requirements

| Machine | Required software | Available components |
|---|---|---|
| on any machine | Python 3.10 or later, torch, numpy | the fp64 reference, the planner (`zmoe.plan`) and the algorithm in plain torch (`zmoe.sketch`) |
| on an MI355X | ROCm 7.2.0; PyTorch 2.14.1 built for ROCm 7.2; FlyDSL 0.6.0 at commit `c9220c476479b87b2cfcd5fac37878896a23be17` as a source checkout on `PYTHONPATH`; LLVM at `e2ce52c885` with the eight patches of FlyDSL's `thirdparty/llvm-extensions`, built by FlyDSL's `scripts/build_llvm.sh` | the kernel |

FlyDSL has to be a source checkout, because the kernel imports FlyDSL's `kernels` package and the wheel does not contain it. `import zmoe` itself needs only torch. The following call reports what the package found on your machine:

```python
import zmoe

print(zmoe.kernel_available())
```

On system B this printed `(True, '')`. With the GPU hidden it printed the first line below, and with the FlyDSL checkout taken off `PYTHONPATH` it printed the second:

```
(False, 'torch sees no GPU (torch.cuda.is_available() is False)')
(False, "FlyDSL's `kernels` package is not importable: put the root of a FlyDSL source checkout on PYTHONPATH")
```

## Installation and First Call

```sh
pip install -e .
export PYTHONPATH=/path/to/FlyDSL:$PYTHONPATH   # on the MI355X only
python -m pytest tests -q
```

On system B the last of these commands reported 177 passed and 2 skipped on day 9. The tree has one more test since then, and on day 10 the command reported 178 passed and 2 skipped there. The example below uses the layer in three lines, which are the import, the call of `from_weights` and the call of the layer.

```python
import torch
import zmoe

torch.manual_seed(0)
E, K, H, I, M = 8, 2, 128, 256, 16  # experts, experts per token, hidden, intermediate, tokens
gate = (torch.randn(E, I, H) / H**0.5).to(torch.bfloat16)  # [E, I, H]
up = (torch.randn(E, I, H) / H**0.5).to(torch.bfloat16)  # [E, I, H]
down = (torch.randn(E, H, I) / I**0.5).to(torch.bfloat16)  # [E, H, I]
x = torch.randn(M, H).to(torch.bfloat16)  # [M, H]
topk_weights, topk_ids = torch.softmax(torch.randn(M, E), dim=-1).topk(K, dim=-1)  # [M, K]: float32 and int64

dev = "cuda" if torch.cuda.is_available() else "cpu"
gate, up, down, x, topk_ids, topk_weights = (t.to(dev) for t in (gate, up, down, x, topk_ids, topk_weights))

layer = zmoe.MoEFFN.from_weights(gate, up, down, top_k=K)
y = layer(x, topk_ids, topk_weights)  # [M, H] in bf16
print(layer.backend, tuple(y.shape), y.dtype)
```

The layer takes `x` and the routing weights as float tensors and the ids as integers, and all of them must be on the same device as the weights. The hidden and intermediate sizes have to be multiples of 64, or of 128 with MXFP4 weights. The smallest size in the correctness matrix is 256, and five smaller shapes passed a smoke test of six calls each.

With `backend="auto"`, which is the default, the layer runs the kernel where `kernel_available()` allows it. Elsewhere it runs the fp64 reference and issues one warning that names the reason. With `"kernel"` it raises an error with that reason instead, and with `"reference"` it never imports FlyDSL.

## What a Call Does

1. The layer checks its arguments. A wrong shape raises `ValueError` with the constraint stated in words, and an input that requires grad raises an error as well.
2. The kernel's op picks the tile height from the token count, by the rule given in [2. The Idea](02-the-idea.md#tiles-and-units).
3. The first call at a tile height compiles the build for that height. The guard in [zmoe/kernel/checks/guard.py](../zmoe/kernel/checks/guard.py) reads the final instructions of the build before anything is launched, and a build that it flags is never launched.
4. A call of up to 256 tokens is one launch, in which the compute kernel plans by itself. This applies to layers with at most 256 experts and at most 8 experts per token. A larger call is a plan launch followed by the compute launch, as described in [2. The Idea](02-the-idea.md#building-the-tiles).
5. The op reads the status of the launch. When a flag wait reaches its deadline of 2 s, the op launches the call again or raises an error, and it never returns a partly written y.

The first call at each tile height waits for the guard. On system B, the first call of a small layer (H 256, I 256) took 6.5 s with bf16 weights and 11.6 s with MXFP4 weights. A first call of 4,096 tokens at DeepSeek-V3's shape took 53 to 62 s. The same call took 135 s with `fast=True`, because the guard then reads two builds. With the guard switched off by `ZMOE_SKIP_CHECKS=1`, the first three of these calls took 1.2 s, 1.6 s and 4.7 s. The guard flagged none of the 15 builds of DeepSeek-V3's shape, which are the default builds, the fast builds and the fast builds with channel exponents. Without the guard a miscompiled build can fault or return wrong numbers on a GPU that other people use, so read [compiler_patches/README.md](../compiler_patches/README.md) before you switch it off.

The op updates its work buffers in place. Under `torch.inference_mode()` the layer therefore switches that mode off inside the call, and the y that the kernel returns is then an ordinary tensor. Two layers in the same process take turns on the GPU.

## Weights

The kernel keeps its own copy of bf16 weights, laid out in the order in which it loads them. The weights are therefore in memory twice (2 x 22.5 GB at DeepSeek-V3's shape) until you call `layer.release_weights()` after the first call. Packed MXFP4 weights, which are the four uint8 tensors that FlyDSL's `moe_2stage_a16wmix` takes, are read in place:

```python
w1, s1, w2, s2 = zmoe.pack_mxfp4(gate, up, down)  # codes and scales of gate and up, then of down
sizes = dict(hidden_size=H, intermediate_size=I, num_experts=E)
packed = zmoe.MoEFFN.from_packed_mxfp4(w1, s1, w2, s2, top_k=K, **sizes)
gate_q, up_q, down_q = zmoe.unpack_mxfp4(w1, s1, w2, s2, **sizes)  # the values the layer computes with, in bf16
```

`pack_mxfp4` gives the same bytes as FlyDSL's own packing helpers, which we checked on a toy shape and on one expert of DeepSeek-V3's shape. Keep packed weights in their packed form. Packing the unpacked values again gives different bytes, because a block whose largest magnitude landed on 6 takes the next scale the second time.

## Call Arguments

```python
mask = torch.ones(E, dtype=torch.int32, device=dev)
mask[E // 2 :] = 0  # this shard holds experts 0 to 3
out = torch.empty(M, H, dtype=torch.bfloat16, device=dev)

y7 = layer(x, topk_ids, topk_weights, grid=7)
y_shard = layer(x, topk_ids, topk_weights, expert_mask=mask, out=out)
```

`grid` is the number of workgroups to launch, and `None` selects the kernel's own grid. Every grid gives a correct y, although its last bits can differ from those of another grid. [examples/03_grid_size.py](../examples/03_grid_size.py) runs one call at eight grids. Figure 5.1 repeats the figure of [2. The Idea](02-the-idea.md#grid-size), in which the line of work is cut by the same formula for any value that you pass.

<p align="center">
  <img src="fig/grid.gif" width="720" alt="Animation in which a line of 256 units is cut by the same formula for 6, 8, 12 and 256 workgroups. A square marks every seam, which is a cut that falls inside a tile. With 8 workgroups the cuts fall on the tile boundaries and there is no seam.">
  <br>
  <sub><b>Figure 5.1.</b> The line of work of a call with one token and its eight experts, cut by the same formula for different numbers of workgroups g. The argument <code>grid</code> sets g, and each seam adds one more slab to the sum. Drawn by <a href="anim/grid.py"><code>docs/anim/grid.py</code></a>.</sub>
</p>

A call takes longer on a grid that is larger than the kernel's own grid. In held timing on system B, a grid of 512 workgroups took 1.02 to 1.22 times as long as the kernel's own grid over eight workload points.

`expert_mask` drops the routes of every expert that it marks with 0, so that the layer can be used as an expert-parallel shard. The tensor passed as `out` receives y.

## The Fast Variant

```python
fast = zmoe.MoEFFN.from_weights(gate, up, down, top_k=K, weight_format="mxfp4", fast=True)
```

With MXFP4 weights, `fast=True` selects builds whose partial outputs take 16 bits instead of 32, so the last bits of y differ from those of the default. The fast variant keeps the default's tolerance where the output channels of a layer are of one scale, as they are in layers 3 to 59 of our sample of the public DeepSeek-V3 checkpoint. On a layer like the last layer of that checkpoint the op adds channel exponents by itself, and we do not claim the tolerance there. See [3. The Kernel](03-the-kernel.md#the-fast-variant) for what the flag switches on, and [6. Experiments](06-experiments.md#tolerance-of-the-fast-variant) for the probe that shows where the variant leaves the tolerance.

## Status Checks and Shared GPUs

```python
lazy = zmoe.MoEFFN.from_weights(gate, up, down, top_k=K, check="next")
y = lazy(x, topk_ids, topk_weights)  # returns after the launch
lazy.finish()  # waits for the launch and checks it
```

With `check=True`, the default, the layer synchronizes and checks every call. With `"next"` it checks a call at the start of the next one, and with `False` it leaves every check to `finish()`. That method launches a failed call again where it can and raises an error otherwise.

When two processes run the layer on one GPU, pass `share_n=2` in both of them. With the default value, two launches that meet on the GPU wait for each other until the deadline of 2 s and are then launched again. A layer that is built with `share_n` above 1 does not have the single plan launch. Its calls above 256 tokens run FlyDSL's sorter and the plan kernel as separate launches before the compute launch. This case is described with the other limitations in [6. Experiments](06-experiments.md#limitations).

## Checking an Output

```python
from zmoe.reference import explain_ties

y_ref = zmoe.moe_ffn_reference(x, topk_ids, topk_weights, gate, up, down)  # fp64
result = zmoe.tolerance(y, y_ref)
print(result["n_bad"], result["nan"])  # elements outside the tolerance; a NaN in y
if result["n_bad"]:
    ties = explain_ties(y, y_ref, x, topk_ids, topk_weights, gate, up, down)
    print(ties["explained"], ties["flips"], ties["farthest"])
```

On the reference this prints `0 False`. On the kernel, `tolerance` can count a few elements outside the tolerance. The kernel rounds the intermediate h to bf16 from fp32 sums and the reference rounds it from fp64 sums, so a neuron on a rounding tie can go to the other value. `explain_ties` tests whether that is the cause. We ran this check on 4,096 tokens with balanced routing at DeepSeek-V3's shape, with MXFP4 weights and seed 0. This routing is synthetic and gives every expert exactly 128 rows. In that call 7 of 29,360,128 elements were outside the tolerance, and all of them came from 2 neurons that were within 0.00003 bf16 steps of their tie.

## Running without the Device

`zmoe.sketch` computes the sum the way the kernel schedules it. On five workgroups, the call of the first example has 3 seams and 10 [slabs](glossary.md#kernel-objects), and no element of its output is outside the tolerance:

```python
from zmoe.sketch import moe_ffn_sketch

on_cpu = [t.cpu() for t in (x, topk_ids, topk_weights, gate, up, down)]
y_sketch, record = moe_ffn_sketch(*on_cpu, g=5)
print(record.plan.kind, record.plan.seams, record.slabs, zmoe.tolerance(y_sketch, y_ref.cpu())["n_bad"])
```

```
equal-unit 3 10 0
```

`zmoe.plan` runs the kernel's cut arithmetic on the host. The following call plans one token and its eight experts on six workgroups:

```python
from zmoe.plan import plan_topk

print(plan_topk([[3, 17, 42, 99, 128, 200, 201, 255]], 256, g=6))
```

```
8 tiles of 16 rows, 32 units each: 256 units on the work line
grid 6, 6 ranks, equal-unit cut: 0 42 85 128 170 213 256
rank  launch id  units       pieces: tile [first unit, end unit) -> slab
   0          0  [  0,  42)  0 [0, 32) -> 0   1 [0, 10) -> 1
   1          1  [ 42,  85)  1 [10, 32) -> 2   2 [0, 21) -> 3
   2          2  [ 85, 128)  2 [21, 32) -> 4   3 [0, 32) -> 5
   3          3  [128, 170)  4 [0, 32) -> 7   5 [0, 10) -> 8
   4          4  [170, 213)  5 [10, 32) -> 9   6 [0, 21) -> 10
   5          5  [213, 256)  6 [21, 32) -> 11   7 [0, 32) -> 12
4 seams, 12 slabs; tiles with more than one writer: 1 2 5 6
6 reducers (launch ids 0 to 5): 38 38 37 37 37 37 of the 224 lines of y
```

## Modifying the Kernel

When you change the kernel, first run `python benchmarks/check_build.py`, which is described in [benchmarks/README.md](../benchmarks/README.md). The script compiles the default builds without launching them, and the miscompile detector and the static check of local memory read every listing. The torch layer installs the guard, whereas code that calls the kernel's op directly has to call `zmoe.kernel.checks.guard.install()` itself.

A module that defines a FlyDSL kernel has to import FlyDSL at module level, because FlyDSL resolves a kernel's argument types in the globals of its module. On day 9 a kernel of ours whose imports sat inside a function was compiled with untyped arguments and faulted at its first launch. On a GPU that you share with other people, never launch a build that the checks flag.

The kernel's own tests are in [tests/kernel/](../tests/kernel/).

## See Also

- [6. Experiments](06-experiments.md) reports where the layer wins and where it loses against the baseline, and lists its limitations.
- [3. The Kernel](03-the-kernel.md) describes what a launch does.

---
<p align="right"><a href="04-where-the-time-goes.md">&larr; previous</a> &nbsp;|&nbsp; <a href="README.md">Contents</a> &nbsp;|&nbsp; <a href="06-experiments.md">next &rarr;</a></p>
