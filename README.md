# Z-MoE: Zero-Bubble Mixture-of-Experts

[![tests](https://github.com/neoblizz/z-moe/actions/workflows/tests.yml/badge.svg)](https://github.com/neoblizz/z-moe/actions/workflows/tests.yml)
[![license](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

[The Idea](docs/02-the-idea.md) | [Using Z-MoE from PyTorch](docs/05-using-it.md) | [Experiments](docs/06-experiments.md) | [What Did Not Work](docs/07-what-did-not-work.md) | [Documentation](docs/README.md) | [Cite](#how-to-cite-z-moe)

Z-MoE is a GPU kernel for the feed-forward layer of a Mixture-of-Experts (MoE) model, written in
[FlyDSL](https://github.com/ROCm/FlyDSL) for the AMD Instinct MI355X. It extends the idea of
[Stream-K](https://arxiv.org/abs/2301.03598) from matrix multiplication to this layer.

The MoE kernels that we started from are tile-centric, which means that a workgroup computes a whole tile
of one expert's token rows. Because the tokens choose their experts, the tiles come out unequal. In Z-MoE we lay
out the work of one call as one line of equal units, and every workgroup takes an equal share of that line, which it
finds by an integer division. The partial outputs are summed once at the end, without atomics. When the tiles fit the
grid, the same division gives a workgroup a whole tile or an equal slice of one, and the kernel chooses such a grid
by a rule of its own when that grid costs less ([2. The Idea](docs/02-the-idea.md)).

We measured Z-MoE against FlyDSL's two-stage MoE kernel at its best configuration, which we refer to as the baseline.
We ran the comparison on two MI355X systems, which we call A and B, and every measurement uses
the layer shape of DeepSeek-V3. With recorded routing, Z-MoE takes 0.93 to 0.98 of the baseline's time at the
standard prefill points from 512 to 3,072 tokens. The point at 1,536 tokens is not counted, because the mean time
of its hold was an artifact of the hold ([6. Experiments](docs/06-experiments.md)). For one token of decode, also
with recorded routing, Z-MoE takes 0.88 to 0.89 of the baseline's time. With balanced routing at 4,096 tokens,
where every expert receives exactly 128 rows, it takes 0.81 to 0.82. This workload is synthetic, and it is the best
case for an equal cut. Z-MoE is slower than the baseline at 16 and 64 tokens of decode, where it takes 1.05 and
1.10 of the baseline's time. It is also slower at five points with uniform or balanced routing between 16 and
1,024 tokens, where it takes 1.01 to 1.07. One of these five points is not counted on system B.

This repository contains the kernel and the record of the eight days of work that produced it, and the
[Repository Layout](#repository-layout) section lists its parts. We cut the kernel source down and split it
into modules after the measurements. Every build of the kernel still compiles to the same instructions as the
kernel that we measured, which `benchmarks/check_build.py` shows with the md5 of the instruction listings, and
the kernel returns the same output bits.

We call a clock tick in which a matrix unit has nothing to do a bubble, which is where the
name Zero-Bubble Mixture-of-Experts comes from. Zero bubbles is the goal, and the kernel has not reached it.
We report how far it is from that goal in [6. Experiments](docs/06-experiments.md).

<p align="center">
  <img src="docs/fig/schedule.gif" width="720" alt="Animation of two schedules of the same six tiles of unequal cost on four workgroups, drawn with one lane per workgroup. When each workgroup takes the next whole tile, one lane ends at 75 cost blocks while two lanes end at 32 and 35 and are idle after that. When the tiles are laid on one line and the line is cut into four equal shares, all four lanes end between 52 and 54.">
  <br>
  <sub><b>Figure 1.</b> Two schedules of six tiles of unequal cost on four workgroups, in the planner's cost blocks, which are not timings. The schedule of whole tiles is not the baseline, whose tiles are small and whose compute units stay occupied (<a href="docs/01-the-problem.md">1. The Problem</a>). When whole tiles are handed out in turn, the last workgroup ends at 75 cost blocks, and when the tiles are laid on one line that is cut into equal shares, it ends at 54. Drawn by <a href="docs/anim/schedule.py"><code>docs/anim/schedule.py</code></a> from the planner in this repository.</sub>
</p>

## Quick Start

You do not need the GPU for a first look, because the reference, the planner and the algorithm in plain
torch run wherever torch runs.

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

The last line of your output must match the one above. On an MI355X the first line reads `backend: kernel`. Three
more examples accompany the chapters of the documentation:

| Example | Output |
|---|---|
| [`02_from_torch.py`](examples/02_from_torch.py) | an MoE block as it sits in a model, then the same block with its experts stacked into the layer |
| [`03_grid_size.py`](examples/03_grid_size.py) | one call at seven grid sizes and at the kernel's own grid, with a correct y at every grid and the cost of each seam in partial outputs |
| [`04_read_a_plan.py`](examples/04_read_a_plan.py) | the plan of Figure 1 as text, listing the units of each tile that every workgroup owns |

## Using Z-MoE from PyTorch

```python
import zmoe

layer = zmoe.MoEFFN.from_weights(gate, up, down, top_k=8)   # gate, up: [E, I, H]; down: [E, H, I]
y = layer(x, topk_ids, topk_weights)                        # x: [M, H]; ids and weights: [M, K]; y: [M, H] in bf16
```

On an MI355X with ROCm and a FlyDSL checkout the call runs the kernel. A call of up to 256 tokens is one launch,
and a larger call is a plan launch followed by the compute launch. On any other machine the call runs an fp64
reference and says so once. The layer is for inference and takes its weights in bf16 or as packed MXFP4.
`MoEFFN(..., fast=True)` selects a faster variant with half-size partial outputs, and the last bits of its output
differ from those of the default. The installation, the arguments and the
limits are described in [5. Using Z-MoE from PyTorch](docs/05-using-it.md).

## How It Works

1. The layer can be written as one sum, in which every neuron of an expert is a complete chain
   of gate, up, activation and down. No chain reads the result of another, and only the addition into the
   output joins the chains ([2. The Idea](docs/02-the-idea.md)).
2. We lay out all the work of a call as one line of units, where a unit is 64 neurons of a tile. Workgroup `w`
   of `g` owns the units from `w * T // g` to `(w + 1) * T // g` of the T units on the line, and a unit finds
   its tile by a divmod. The grid size `g` is an argument of the call.
3. The units of one tile that a workgroup owns form a piece. A workgroup computes all three
   products (gate, up and down) for each of its pieces, so no workgroup waits
   for another while it works ([3. The Kernel](docs/03-the-kernel.md)).
4. The partial outputs are private to the workgroup that writes them, and they are summed in a fixed order. The
   kernel therefore needs no atomics, and its output has the same bits on every run.
5. The workgroups share one memory stream, so when some of them are idle the others run faster, and the capacity of
   an idle workgroup is not lost one for one. We counted the bytes that a call moves through this stream, and the
   count led to the even layout of an expert's rows ([4. Where the Time Goes](docs/04-where-the-time-goes.md)).

[`zmoe/sketch.py`](zmoe/sketch.py) is the algorithm without the device, in about 120 lines of torch. It executes the
same schedule for any grid size, but slowly.

<p align="center">
  <img src="docs/fig/bubbles.gif" width="720" alt="Animation of two lanes of 32 compute units over time, one lane for the baseline and one for Z-MoE. In the lane of the baseline the matrix units are busy a little over half of the time across its two kernels. The lane of Z-MoE is nearly full, with short notches between passes, and its matrix units go idle for the final sum.">
  <br>
  <sub><b>Figure 2.</b> Activity of the matrix units of the baseline and of Z-MoE during one call of 4,096 balanced tokens at DeepSeek-V3's shape, from thread traces of one launch of each kernel on system B. The matrix units are busy for 56 % and 54 % of the time in the two kernels of the baseline and for 75 % of the time in Z-MoE. Drawn by <a href="docs/anim/bubbles.py"><code>docs/anim/bubbles.py</code></a>.</sub>
</p>

## Results

The table below gives the time of Z-MoE divided by the time of FlyDSL's `moe_2stage_a16wmix` at its best
configuration, with both kernels [held](docs/01-the-problem.md#terms-and-conventions) in the same run. A ratio
below 1 means that Z-MoE is faster. Each cell gives the ratio on system A followed by the ratio on system B. The
layer has DeepSeek-V3's shape (256 experts, 8 per token, H 7,168, I 2,048) with MXFP4 weights. Recorded routing is a
replay of the expert ids that another model, Qwen3-30B-A3B, chose on long coding sessions, and the data and the
chapters call it real routing.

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

The following table counts the wins, ties and losses over the standard points.

| Build | System | Wins | Ties | Losses | Points counted |
|---|---|---|---|---|---|
| Default | A | 15 | 1 | 7 | 23 |
| Default | B | 14 | 2 | 6 | 22 |
| Fast variant | A | 17 | 1 | 7 | 25 |
| Fast variant | B | 17 | 1 | 6 | 24 |

Every point and the method are given in [6. Experiments](docs/06-experiments.md). The data are in
[`results/`](results/), and `python results/summarize.py` recounts the wins, ties and losses from them.

<p align="center">
  <img src="docs/fig/results.png" width="720" alt="A dot chart of the 25 standard points in four groups. Each mark is the time of Z-MoE divided by the time of the baseline, for the default build and the fast variant on both systems. Most marks lie to the left of 1.00, where Z-MoE is faster, and the marks to the right of it belong to calls of 16 to 1,024 tokens. A ratio that is not counted has no mark, and the letters n.c. stand at the right end of its line.">
  <br>
  <sub><b>Figure 3.</b> Time of Z-MoE relative to the baseline at every standard point, including the points that Z-MoE loses, for the default build and the fast variant on both systems. Drawn by <a href="docs/anim/results.py"><code>docs/anim/results.py</code></a> from <a href="results/table_of_record.csv"><code>results/table_of_record.csv</code></a>.</sub>
</p>

## Limitations

Z-MoE loses to the baseline in two ways. The first appears at 16 and 64 tokens of decode, where the two kernels move
the same number of bytes to within 2.5 %. Z-MoE loses time there in the tail of the call, in which its workgroups
end one after the other while the many short workgroups of the baseline keep the device full. The second appears at
mid-size prefill, at the points where Z-MoE moves more bytes than the baseline. At 1,024 balanced tokens the hardware
counters show 10 % more bytes, because every piece of a tile stores a partial output that a reducer loads again, and
because later passes fetch their operand again. At 576 tokens of recorded routing Z-MoE moved 7 % more bytes until
the even layout removed 456 MB from the call. This call is not one of the standard points. It now reads fewer bytes
than the baseline, but with the default build it still takes 1.02 to 1.03 of the baseline's time, and we have no
explanation for the remaining difference.

We did not run real weights with real inputs, and we did not run a whole model. The numbers are for one
layer that is called back to back with synthetic weights. The recorded routing is that of another model
(Qwen3-30B-A3B), mapped onto 256 experts. The kernel is written for one device, and its default build assumes that no
other waiting kernel shares the GPU. The limits are listed in [6. Experiments](docs/06-experiments.md#limitations).

## What Did Not Work

In [7. What Did Not Work](docs/07-what-did-not-work.md) we describe sixteen ideas, and for each one we give the
bound that made it look right and the measurement that stopped it. We list five of them here:

- One idea was to let the workgroups that have finished help the late ones. Counted in idle compute-unit time,
  this promised 0.945 to 0.972 of the call's time at decode, but a replay against the shared memory
  stream gave 0.994 to 0.998.
- We ran the kernel with grids as fine as the baseline's. Every grid gives a correct y, but at 2,560 to 35,840
  workgroups the call takes 1.61 to 5.14 times the baseline's time.
- A unit of 32 neurons was meant to even out the tail at 16 tokens. However, a tile of 64 half-units is cut into
  three slices of 21, 21 and 22, so the largest share is still 11 units.
- Partial outputs in half precision took 0.934 of the default's time at 4,096 balanced tokens, but they fail 100 of
  the 350 rows of the correctness matrix.
- Another idea was to give each of the heaviest tiles two workgroups. At 576 tokens of recorded routing, 15 to 67 of
  the 256 workgroups own nothing while the tiles with four real row blocks end last. Splitting those tiles would
  return 8.7 % if a pass cost the same at any load, but a replay of stored timestamps gives 0.995.
  Both of these numbers are computed.

## Repository Layout

| Path | Description | Chapter |
|---|---|---|
| [`zmoe/nn.py`](zmoe/nn.py), [`functional.py`](zmoe/functional.py) | `MoEFFN`, the torch module, and `moe_ffn` | [5](docs/05-using-it.md) |
| [`zmoe/reference.py`](zmoe/reference.py), [`mxfp4.py`](zmoe/mxfp4.py) | the fp64 reference with its tolerance; the MXFP4 codec in plain torch | [6](docs/06-experiments.md) |
| [`zmoe/plan.py`](zmoe/plan.py) | the planner on the host: tiles, units, the cut, pieces, reducers | [2](docs/02-the-idea.md) |
| [`zmoe/sketch.py`](zmoe/sketch.py) | the algorithm in plain torch | [3](docs/03-the-kernel.md) |
| [`zmoe/kernel/`](zmoe/kernel/) | the FlyDSL kernel (`config.py`, `compute.py`, `plan_kernels.py`, `zmoe.py`, `op.py`, `cut.py`) and the checks that read every build before its first launch | [3](docs/03-the-kernel.md) |
| [`examples/`](examples/) | four example scripts | |
| [`benchmarks/`](benchmarks/) | the checks and experiments as plain scripts | [9](docs/09-reproduce.md) |
| [`results/`](results/) | the data behind every table and figure | [6](docs/06-experiments.md) |
| [`docs/`](docs/README.md) | nine chapters and a glossary; `docs/anim/` draws every figure | |
| [`tests/`](tests/) | tests that run on a laptop; `tests/kernel/` needs the device | [9](docs/09-reproduce.md) |
| [`compiler_patches/`](compiler_patches/) | a patch for an LLVM register-allocator defect | [8](docs/08-lessons-learned.md) |

## Reproducing the Results

`python -m pytest tests -m "not gpu"` runs on a laptop, and every figure can be redrawn from `results/`
with its script in `docs/anim/`. On an MI355X, `benchmarks/check_build.py` prints the md5 of every instruction
listing and `benchmarks/output_bits.py` checks the hash of the output bits, and
[benchmarks/README.md](benchmarks/README.md) has the values of the kernel that we measured.
In [9. Reproducing the Results](docs/09-reproduce.md) we give the command for
every table and figure, what it needs, and what we did not run again.

## How to Cite Z-MoE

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

## License and Acknowledgments

MIT; see [LICENSE](LICENSE). The kernel is written in [FlyDSL](https://github.com/ROCm/FlyDSL), and the
baseline we measure against is FlyDSL's own MoE kernel. [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md) lists the
material of other projects in this tree with its terms: lines that follow FlyDSL, a patch to LLVM, and the fonts of
the figures.
