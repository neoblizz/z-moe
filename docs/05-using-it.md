[Z-MoE](../README.md) / [Chapters](README.md) / 5. Using it

# 5. From a torch module to one launch

The layer is one torch module, and calling it takes three lines. Its first call compiles a build and reads the build's instructions before anything is launched; a call of up to 256 tokens is then one launch, a larger one two. The code is [zmoe/nn.py](../zmoe/nn.py) and [zmoe/backend.py](../zmoe/backend.py), and the four [examples/](../examples/) run what this chapter shows.

What this chapter quotes from the device was printed or counted on system B on day 9, the first day of the release check, when we ran the scripts and tests from the published tree. Systems A and B and held timing are defined in [chapter 1](01-the-problem.md#how-to-read-the-numbers) and the [glossary](glossary.md#measuring).

## What you need, and what the package found

| use | what must be installed | what runs |
|---|---|---|
| on any machine | Python 3.10 or later, torch, numpy | the fp64 reference, the planner (`zmoe.plan`) and the algorithm in plain torch (`zmoe.sketch`) |
| on an MI355X | ROCm 7.2.0; PyTorch 2.14.1 built for ROCm 7.2; FlyDSL 0.6.0 at commit `c9220c476479b87b2cfcd5fac37878896a23be17` as a source checkout on `PYTHONPATH`; LLVM at `e2ce52c885` with the eight patches of FlyDSL's `thirdparty/llvm-extensions`, built by FlyDSL's `scripts/build_llvm.sh` | the kernel |

FlyDSL must be a source checkout: the kernel imports its `kernels` package, which the wheel does not contain. `import zmoe` needs torch alone. Ask the package what it found:

```python
import zmoe

print(zmoe.kernel_available())
```

On system B it printed `(True, '')`. With the GPU hidden, and then with the FlyDSL checkout off `PYTHONPATH`, it printed:

```
(False, 'torch sees no GPU (torch.cuda.is_available() is False)')
(False, "FlyDSL's `kernels` package is not importable: put the root of a FlyDSL source checkout on PYTHONPATH")
```

## Install it and call it once

```sh
pip install -e .
export PYTHONPATH=/path/to/FlyDSL:$PYTHONPATH   # on the MI355X only
python -m pytest tests -q
```

On system B the suite read 177 passed, 2 skipped. The layer is three lines: the import, `from_weights` and the call.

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

`x` and the routing weights are float tensors and the ids integers, all on the device of the weights. Hidden and intermediate sizes are multiples of 64 (128 with MXFP4 weights); the correctness matrix starts at 256, and five smaller shapes passed a smoke test of six calls each.

`backend="auto"`, the default, runs the kernel where `kernel_available()` allows it and the fp64 reference elsewhere, with one warning that names the reason. `"kernel"` raises that reason, and `"reference"` never imports FlyDSL.

## What happens at a call

1. The layer checks its arguments: a wrong shape raises `ValueError` with the constraint in words, and an input that requires grad raises.
2. The op picks the tile height from the token count ([the rule of chapter 2](02-the-idea.md#tiles-units-and-one-line-of-work)).
3. The first call at a height compiles that build, and the guard ([zmoe/kernel/checks/guard.py](../zmoe/kernel/checks/guard.py)) reads its final instructions before anything is launched. A build it flags is never launched.
4. A call of up to 256 tokens is one launch, in which the compute kernel plans by itself (at most 256 experts, 8 per token). A larger call is a plan launch and the compute launch ([chapter 2](02-the-idea.md#how-a-call-learns-its-tiles)).
5. The op reads the status of the launch. After a flag-wait deadline of 2 s it launches the call again or raises; y is never returned partly written.

A first call waits for the guard. On system B it took 6.5 s with bf16 and 11.6 s with MXFP4 weights for a small layer (H 256, I 256), and 53 to 62 s at 4,096 tokens of DeepSeek-V3's shape. With `fast=True` the large call waited 135 s, because the guard then reads two builds. With the guard switched off by `ZMOE_SKIP_CHECKS=1` the first three read 1.2 s, 1.6 s and 4.7 s. All 15 builds of DeepSeek-V3's shape (default, fast, fast with channel exponents) read clean. Without the guard a miscompiled build can fault or return wrong numbers on a GPU that others use: read [compiler_patches/README.md](../compiler_patches/README.md) first.

The op updates its work buffers in place, so under `torch.inference_mode()` the layer switches that mode off inside the call, and the kernel's y is an ordinary tensor. Two layers in one process take turns on the GPU.

## Weights: bf16 is copied once, packed MXFP4 is read in place

The kernel keeps its own copy of bf16 weights in load order, so they are in memory twice (DeepSeek-V3's shape: 2 x 22.5 GB) until you call `layer.release_weights()` after the first call. Packed MXFP4 weights, the four uint8 tensors of FlyDSL's `moe_2stage_a16wmix`, are read in place:

```python
w1, s1, w2, s2 = zmoe.pack_mxfp4(gate, up, down)  # codes and scales of gate and up, then of down
sizes = dict(hidden_size=H, intermediate_size=I, num_experts=E)
packed = zmoe.MoEFFN.from_packed_mxfp4(w1, s1, w2, s2, top_k=K, **sizes)
gate_q, up_q, down_q = zmoe.unpack_mxfp4(w1, s1, w2, s2, **sizes)  # the values the layer computes with, in bf16
```

`pack_mxfp4` is byte-equal to FlyDSL's own packing helpers (a toy shape and one expert of DeepSeek-V3's shape). Keep packed weights packed: packing the unpacked values again gives other bytes, because a block whose largest magnitude landed on 6 takes the next scale the second time.

## The arguments of a call

```python
mask = torch.ones(E, dtype=torch.int32, device=dev)
mask[E // 2 :] = 0  # this shard holds experts 0 to 3
out = torch.empty(M, H, dtype=torch.bfloat16, device=dev)

y7 = layer(x, topk_ids, topk_weights, grid=7)
y_shard = layer(x, topk_ids, topk_weights, expert_mask=mask, out=out)
```

`grid` is the number of workgroups to launch, and `None` is the kernel's own grid. Any grid gives a correct y, possibly with other last bits ([examples/03_grid_size.py](../examples/03_grid_size.py) runs eight). Figure 5.1 is the picture of [chapter 2](02-the-idea.md#the-grid-size-is-a-number-you-pass) again: the same formula cuts the same line of work for any value you pass.

<p align="center">
  <img src="fig/grid.gif" width="720" alt="The same line of 256 units is cut for 6, 8, 12 and 256 workgroups by one formula; at 8 the cuts fall on the tile boundaries and there is no seam.">
  <br>
  <sub><b>Figure 5.1.</b> The argument <code>grid</code> is the g of this picture: one formula, any number of workgroups, and one more slab to sum for every seam. Drawn by <a href="anim/grid.py"><code>docs/anim/grid.py</code></a>.</sub>
</p>

A grid above the kernel's own costs time: 512 workgroups took 1.02 to 1.22 of the time at the kernel's own grid over eight workload points (held timing, system B). `expert_mask` drops the routes of every expert it marks 0, which is an expert-parallel shard, and `out` receives y.

## The fast variant changes the last bits

```python
fast = zmoe.MoEFFN.from_weights(gate, up, down, top_k=K, weight_format="mxfp4", fast=True)
```

With MXFP4 weights `fast=True` selects builds whose partial outputs take 16 bits in place of 32, so the last bits of y differ from the default's. It keeps the default's tolerance where the output channels of a layer are of one scale, as in layers 3 to 59 of our sample of the public DeepSeek-V3 checkpoint. On a layer like that checkpoint's last the op adds channel exponents by itself, and we do not claim the tolerance there. [Chapter 3](03-the-kernel.md#the-fast-variant-half-size-partial-outputs-and-two-cut-levers) has what the flag switches on, and [chapter 6](06-experiments.md#the-fast-variants-tolerance-probed-with-one-scaled-channel) the probe that shows where it leaves the tolerance.

## When a call is checked, and two processes on one GPU

```python
lazy = zmoe.MoEFFN.from_weights(gate, up, down, top_k=K, check="next")
y = lazy(x, topk_ids, topk_weights)  # returns after the launch
lazy.finish()  # waits for the launch and checks it
```

`check=True`, the default, synchronizes and checks every call, `"next"` checks a call at the start of the next one, and `False` leaves every check to `finish()`, which launches a failed call again where it can and raises otherwise.

Two processes on one GPU pass `share_n=2`. With the default, two launches that meet wait for each other until the 2 s deadline and are launched again ([the limits in chapter 6](06-experiments.md#limits-you-should-know-before-serving-with-it)).

## Checking an output yourself

```python
from zmoe.reference import explain_ties

y_ref = zmoe.moe_ffn_reference(x, topk_ids, topk_weights, gate, up, down)  # fp64
result = zmoe.tolerance(y, y_ref)
print(result["n_bad"], result["nan"])  # elements outside the tolerance; a NaN in y
if result["n_bad"]:
    ties = explain_ties(y, y_ref, x, topk_ids, topk_weights, gate, up, down)
    print(ties["explained"], ties["flips"], ties["farthest"])
```

On the reference this prints `0 False`. On the kernel `tolerance` can count a few elements outside: the kernel rounds the intermediate h to bf16 from fp32 sums and the reference from fp64, so a neuron on a rounding tie can go to the other value. `explain_ties` tests for that. With 4,096 tokens and balanced routing at DeepSeek-V3's shape (synthetic: every expert gets exactly 128 rows; MXFP4 weights, seed 0) 7 of 29,360,128 elements were outside, all from 2 neurons within 0.00003 bf16 steps of their tie.

## Without the device

`zmoe.sketch` computes the sum the way the kernel schedules it. The call above on five workgroups has 3 seams, 10 slabs ([glossary](glossary.md#the-kernels-objects)) and no element outside the tolerance:

```python
from zmoe.sketch import moe_ffn_sketch

on_cpu = [t.cpu() for t in (x, topk_ids, topk_weights, gate, up, down)]
y_sketch, record = moe_ffn_sketch(*on_cpu, g=5)
print(record.plan.kind, record.plan.seams, record.slabs, zmoe.tolerance(y_sketch, y_ref.cpu())["n_bad"])
```

```
equal-unit 3 10 0
```

`zmoe.plan` is the kernel's cut arithmetic on the host, here for one token and its eight experts on six workgroups:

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

## If you change the kernel

Run `python benchmarks/check_build.py` first ([benchmarks/README.md](../benchmarks/README.md)): it compiles the default builds without a launch, and the miscompile detector and the static check of local memory read every listing. The torch layer installs the guard; code that calls the kernel's op directly calls `zmoe.kernel.checks.guard.install()` itself. A module that defines a FlyDSL kernel imports FlyDSL at module level. FlyDSL resolves a kernel's argument types in the globals of its module: a kernel of ours whose imports sat inside a function compiled with untyped arguments and faulted at its first launch on day 9. Never launch a build that the checks flag on a GPU that others share. The kernel's own tests are in [tests/kernel/](../tests/kernel/).

## Read next

- [6. Experiments](06-experiments.md): where the layer wins and loses, and its limits.
- [3. The kernel](03-the-kernel.md): what the launch does.

---
<p align="right"><a href="04-where-the-time-goes.md">&larr; previous</a> &nbsp;|&nbsp; <a href="README.md">Contents</a> &nbsp;|&nbsp; <a href="06-experiments.md">next &rarr;</a></p>
