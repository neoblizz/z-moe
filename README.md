# Z-MoE: Zero-Bubble Mixture-of-Experts

[![tests](https://github.com/neoblizz/z-moe/actions/workflows/tests.yml/badge.svg)](https://github.com/neoblizz/z-moe/actions/workflows/tests.yml)
[![license](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

[How it works](docs/02-the-idea.md) | [Use it from torch](docs/05-using-it.md) | [Experiments](docs/06-experiments.md) | [What did not work](docs/07-what-did-not-work.md) | [All chapters](docs/README.md) | [Cite](#how-to-cite-z-moe)

Z-MoE is a GPU kernel for the feed-forward layer of a Mixture-of-Experts model, written in
[FlyDSL](https://github.com/ROCm/FlyDSL) for the AMD Instinct MI355X. It carries the idea of
[Stream-K](https://arxiv.org/abs/2301.03598) from matrix multiplication to this layer. The work of one call is laid
out as one line of equal units, every workgroup takes an equal share of that line by an integer division, and the
partial outputs are summed once, at the end, without atomics. Where the tiles fit the grid, the same division hands a
workgroup a whole tile or an equal slice of one, and the kernel's own rule picks such a grid when that costs less
([chapter 2](docs/02-the-idea.md)).

The MoE kernels we started from are tile-centric: a workgroup computes a whole tile of one expert's token rows.
Tokens choose their experts, so the tiles come out unequal. We measured Z-MoE against FlyDSL's two-stage MoE kernel
at its best configuration, on two MI355X systems, always at DeepSeek-V3's layer shape. With recorded routing it
takes 0.93 to 0.98 of that kernel's time at the standard prefill points from 512 to 3,072 tokens, and 0.88 to 0.89
for one token of decode. The point at 1,536 tokens is not counted: the mean time of its hold was an artifact of the
hold ([chapter 6](docs/06-experiments.md)). At 4,096 tokens with balanced routing, in which every expert gets
exactly 128 rows (synthetic, and the best case for an equal cut), it takes 0.81 to 0.82. It loses at 16 and 64
tokens of decode (1.05 and 1.10 of the baseline's time) and at five points of uniform or balanced routing between
16 and 1,024 tokens (1.01 to 1.07; one of the five is not counted on system B).

This repository holds the kernel as it was measured and the record of the eight days that produced it; the
[repository map](#repository-map) lists the parts. A bubble is a clock tick in which a matrix unit has nothing to
do. Zero is the goal in the name; the kernel is not there, and [chapter 6](docs/06-experiments.md) says how far it
is.

<p align="center">
  <img src="docs/fig/schedule.gif" width="720" alt="Six tiles of unequal cost on four workgroups, twice. Handed out as whole tiles in turn, one workgroup ends at 75 cost blocks while two are done at 32 and 35. Laid on one line and cut into four equal shares, all four end between 52 and 54.">
  <br>
  <sub><b>Figure 1.</b> Six tiles of unequal cost on four workgroups: handed out whole in turn, the last workgroup ends at 75 cost blocks; as one line cut into equal shares, at 54. The planner's cost blocks, not a timing, and not the baseline: its tiles are small and its compute units stay occupied (<a href="docs/01-the-problem.md">chapter 1</a>). Drawn by <a href="docs/anim/schedule.py"><code>docs/anim/schedule.py</code></a> from the planner in this repository.</sub>
</p>

## Quick start

You do not need the GPU for a first look. The reference, the planner and the algorithm in plain torch run wherever
torch runs.

```sh
git clone https://github.com/neoblizz/z-moe && cd z-moe
pip install -e .
python examples/01_hello.py
```

```
backend: reference
y: (16, 128) torch.bfloat16
outside the tolerance of the loop: 0 of 2048 elements
```

The last line is the one that must match. On an MI355X the first line reads `backend: kernel`. Three more examples
follow the chapters:

| example | what it prints |
|---|---|
| [`02_from_torch.py`](examples/02_from_torch.py) | an MoE block as it sits in a model, then the same block with its experts stacked into the layer |
| [`03_grid_size.py`](examples/03_grid_size.py) | one call at seven grid sizes: a correct y every time, and what each seam costs in partial outputs |
| [`04_read_a_plan.py`](examples/04_read_a_plan.py) | the plan of Figure 1 as text: which units of which tiles each workgroup owns |

## Use it from torch

```python
import zmoe

layer = zmoe.MoEFFN.from_weights(gate, up, down, top_k=8)   # gate, up: [E, I, H]; down: [E, H, I]
y = layer(x, topk_ids, topk_weights)                        # x: [M, H]; ids and weights: [M, K]; y: [M, H] in bf16
```

On an MI355X with ROCm and a FlyDSL checkout the call runs the kernel: one launch for up to 256 tokens, a plan launch
and the compute launch above that. Anywhere else it runs an fp64 reference and says so once. The layer is for
inference; weights are bf16 or packed MXFP4. `MoEFFN(..., fast=True)` selects a faster variant with half-size
partial outputs, whose last bits differ from the default's. [Chapter 5](docs/05-using-it.md) has the installation,
the arguments and the limits.

## How it works

1. The layer is one sum. Every neuron of an expert is a complete chain of gate, up, activation and down. Chains
   never read each other, and only the addition into the output joins them. ([2. The idea](docs/02-the-idea.md))
2. All work is one line of units. A unit is 64 neurons of a tile. Workgroup `w` of `g` owns the units from
   `w * T // g` to `(w + 1) * T // g`, and a unit finds its tile by a divmod. The grid size `g` is a number you pass.
3. A workgroup carries its piece through all three products, so no workgroup waits for another while it works.
   ([3. The kernel](docs/03-the-kernel.md))
4. Partial outputs are private, and the sum has a fixed order. That is why the kernel needs no atomics, and why
   its output is the same bits on every run.
5. The workgroups share one memory stream, so an idle workgroup is not capacity lost one for one: those still at
   work run faster. We counted what a call moves through that stream, and the count led to the even layout of an
   expert's rows. ([4. Where the time goes](docs/04-where-the-time-goes.md))

The algorithm without the device is [`zmoe/sketch.py`](zmoe/sketch.py): about 120 lines of torch that execute the same
schedule, slowly, for any grid size.

<p align="center">
  <img src="docs/fig/bubbles.gif" width="720" alt="Two lanes of 32 compute units over time. The baseline's matrix units are busy a little over half of the time across its two kernels. Z-MoE's are nearly full, with short notches between passes, and go idle for the final sum.">
  <br>
  <sub><b>Figure 2.</b> What the matrix units do during one call of 4,096 balanced tokens at DeepSeek-V3's shape: busy 56 % and 54 % of the time in the baseline's two kernels, 75 % in Z-MoE (thread traces of one launch each on system B). Drawn by <a href="docs/anim/bubbles.py"><code>docs/anim/bubbles.py</code></a>.</sub>
</p>

## Results

A ratio is Z-MoE's time over the time of FlyDSL's `moe_2stage_a16wmix` at its best configuration, both
[held](docs/01-the-problem.md#how-to-read-the-numbers) in the same run; below 1 is faster. Cells read system A |
system B. The layer has DeepSeek-V3's shape (256 experts, 8 per token, H 7,168, I 2,048) with MXFP4 weights.
Recorded routing is a replay of the expert ids that another model, Qwen3-30B-A3B, chose on long coding sessions;
the data and the chapters call it real routing.

| Call | Default | `fast=True` |
|---|---|---|
| 512 tokens, recorded prefill routing | 0.939 \| 0.934 | 0.929 \| 0.919 |
| 1,024 tokens, recorded prefill routing | 0.961 \| 0.969 | 0.910 \| 0.908 |
| 3,072 tokens, recorded prefill routing | 0.967 \| 0.983 | 0.941 \| 0.955 |
| 4,096 tokens, balanced routing | 0.814 \| 0.821 | 0.774 \| 0.785 |
| 1 token, recorded decode routing | 0.881 \| 0.894 | the same build |
| 16 tokens, recorded decode routing | 1.049 \| 1.048 | the same build |
| 64 tokens, recorded decode routing | 1.102 \| 1.097 | 1.052 \| 1.056 |
| 512 tokens, uniform routing | 1.059 \| 1.068 | 1.047 \| 1.067 |

Over the standard points the default wins 15, ties 1 and loses 7 of 23 on system A, and 14, 2 and 6 of 22 on system
B. The fast variant reads 17, 1, 7 of 25 and 17, 1, 6 of 24. [Chapter 6](docs/06-experiments.md) has every point and
the method, [`results/`](results/) has the data, and `python results/summarize.py` recounts it.

<p align="center">
  <img src="docs/fig/results.png" width="720" alt="A dot chart of the 25 standard points in four groups: Z-MoE's time over the baseline's for the default build and the fast variant on both systems. Most dots lie left of 1.00; the dots right of it are calls of 16 to 1,024 tokens; a ratio that is not counted has no mark, and the letters n.c. stand at the right end of its line.">
  <br>
  <sub><b>Figure 3.</b> Every standard point, wins and losses, on both systems. Drawn by <a href="docs/anim/results.py"><code>docs/anim/results.py</code></a> from <a href="results/table_of_record.csv"><code>results/table_of_record.csv</code></a>.</sub>
</p>

## Where it does not win

Z-MoE loses in two ways. At 16 and 64 tokens of decode the two kernels move the same bytes within 2.5 %, and Z-MoE
loses in the tail of the call: its workgroups end one after the other while the baseline's many short workgroups
keep the device full. At mid-size prefill it loses where it moves more bytes: 10 % more at 1,024 balanced tokens
(hardware counters), because every piece of a tile stores a partial output that a reducer loads again, and later
passes fetch their operand again. At 576 tokens of recorded routing it moved 7 % more until the even layout took
456 MB off the call. That call, a point outside the standard set, now reads fewer bytes than the baseline and still
takes 1.02 to 1.03 of its time with the default build; we have no account of that rest.

What we did not run: real weights with real inputs, and a whole model. The numbers are for one layer called back to
back with synthetic weights, the recorded routing is another model's (Qwen3-30B-A3B) mapped onto 256 experts, the
kernel is for one device, and its default build assumes that no other waiting kernel shares the GPU.
[Chapter 6](docs/06-experiments.md#limits-you-should-know-before-serving-with-it) lists the limits.

## What we tried that did not work

[Chapter 7](docs/07-what-did-not-work.md) tells sixteen ideas, each with the bound that made it look right and the
measurement that stopped it. Five of them:

- Finished workgroups help late ones. By idle compute-unit time it promised 0.945 to 0.972 at decode; a replay
  against the shared memory stream gave 0.994 to 0.998.
- A grid as fine as the baseline's. Every grid gives a correct y, and at 2,560 to 35,840 workgroups the call takes
  1.61 to 5.14 times the baseline's time.
- A unit of 32 neurons to even out the tail at 16 tokens. 64 half-units in three slices are 21 + 21 + 22, so the
  largest share is still 11 units.
- Partial outputs in half precision. 0.934 of the default's time at 4,096 balanced tokens, and 100 of the 350 rows
  of the correctness matrix fail.
- Two workgroups on the heaviest tiles. At 576 tokens of recorded routing 15 to 67 of the 256 workgroups own
  nothing while the tiles with four real row blocks end last. Splitting those tiles would return 8.7 % if a pass cost
  the same at any load; a replay of stored timestamps says 0.995 (both computed).

## Repository map

| Path | What it is | Chapter |
|---|---|---|
| [`zmoe/nn.py`](zmoe/nn.py), [`functional.py`](zmoe/functional.py) | `MoEFFN`, the torch module, and `moe_ffn` | [5](docs/05-using-it.md) |
| [`zmoe/reference.py`](zmoe/reference.py), [`mxfp4.py`](zmoe/mxfp4.py) | the fp64 reference with its tolerance; the MXFP4 codec in plain torch | [6](docs/06-experiments.md) |
| [`zmoe/plan.py`](zmoe/plan.py) | the planner on the host: tiles, units, the cut, pieces, reducers | [2](docs/02-the-idea.md) |
| [`zmoe/sketch.py`](zmoe/sketch.py) | the algorithm in plain torch | [3](docs/03-the-kernel.md) |
| [`zmoe/kernel/`](zmoe/kernel/) | the FlyDSL kernel as it was measured, and the checks that read every build before its first launch | [3](docs/03-the-kernel.md) |
| [`examples/`](examples/) | four examples that print what they check | |
| [`benchmarks/`](benchmarks/) | the checks and experiments as plain scripts | [9](docs/09-reproduce.md) |
| [`results/`](results/) | the data behind every table and figure | [6](docs/06-experiments.md) |
| [`docs/`](docs/README.md) | nine chapters and a glossary; `docs/anim/` draws every figure | |
| [`tests/`](tests/) | tests that run on a laptop; `tests/kernel/` needs the device | [9](docs/09-reproduce.md) |
| [`compiler_patches/`](compiler_patches/) | a fix for an LLVM register-allocator defect we met on the way | [8](docs/08-what-eight-days-taught-us.md) |

## Reproducing

`python -m pytest tests -m "not gpu"` runs on a laptop, and every figure redraws from `results/` with its script in
`docs/anim/`. On an MI355X, `benchmarks/check_build.py` and `benchmarks/output_bits.py` show that the published
kernel compiles to the instructions and returns the output bits of the kernel we measured.
[Chapter 9](docs/09-reproduce.md) has the command behind every table and figure, what it needs, and what we did not
run again.

## How to cite Z-MoE

Thank you for citing our work.

```bibtex
@software{Osama:2026:ZZM:Code,
  author  = {Osama, Muhammad},
  title   = {{Z-MoE}: Zero-Bubble Mixture-of-Experts},
  year    = {2026},
  month   = dec,
  version = {0.1.0},
  url     = {https://github.com/neoblizz/z-moe}
}
```

Z-MoE builds on Stream-K:

```bibtex
@inproceedings{Osama:2023:SWP,
  author    = {Osama, Muhammad and Merrill, Duane and Cecka, Cris and Garland, Michael and Owens, John D.},
  title     = {{Stream-K}: Work-Centric Parallel Decomposition for Dense Matrix-Matrix Multiplication on the {GPU}},
  booktitle = {Proceedings of the 28th ACM SIGPLAN Annual Symposium on Principles and Practice of Parallel Programming},
  series    = {PPoPP '23},
  year      = {2023},
  month     = feb,
  pages     = {429--431},
  publisher = {ACM},
  doi       = {10.1145/3572848.3577479}
}
```

## License and acknowledgments

MIT; see [LICENSE](LICENSE). The kernel is written in [FlyDSL](https://github.com/ROCm/FlyDSL), and the
baseline we measure against is FlyDSL's own MoE kernel. [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md) lists the
material of other projects in this tree with its terms: lines that follow FlyDSL, a patch to LLVM, and the fonts of
the figures.
