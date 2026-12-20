[Z-MoE](../README.md) / [Chapters](README.md) / 1. The problem

# 1. At DeepSeek-V3's shape, the tile-centric baseline's matrix units are idle almost half the time

The existing kernel fills its compute units and still leaves each matrix unit busy a little over half of the time, although two to four wavefronts share it: each of them issues a matrix instruction in 29 % of its ticks in the first kernel and in 14 % in the second. Z-MoE issues the same matrix instructions with one wavefront per matrix unit, and they are busy 75 % of the call. The baseline is FlyDSL's [`moe_2stage_a16wmix`](https://github.com/ROCm/FlyDSL); the six-tile example at the end of the chapter is computed by [zmoe/plan.py](../zmoe/plan.py) and printed by [examples/04_read_a_plan.py](../examples/04_read_a_plan.py).

## What one call computes

A Mixture-of-Experts (MoE) feed-forward layer holds E experts, each a small gated MLP, and a router sends every token to k of them. For M tokens, one call computes

$$
y_t = \sum_{e \in \mathrm{top}_k(t)} g_{te} W^{\mathrm{down}}_e \left( \mathrm{silu}\left(W^{\mathrm{gate}}_e x_t\right) \odot W^{\mathrm{up}}_e x_t \right)
$$

for every token `t`: two projections of the hidden vector into the intermediate space (gate and up), an activation that multiplies them, a projection back (down), and the sum over the token's k experts with the routing weights `g`. Every timing of record in this repository is for DeepSeek-V3's layer shape: 256 experts, k = 8, hidden width H = 7,168 and intermediate width I = 2,048, with weights in MXFP4 (4-bit codes and one 8-bit scale per 32 elements) and activations in bf16. One expert's weights are 22.3 MiB.

The difficulty is that the tokens choose their experts. A call of M tokens has 8 M token rows to compute, spread over the experts as the router decides. At 4,096 tokens with balanced routing every expert gets exactly 128 rows: that call is synthetic, and the best case for an equal cut. In one 576-token prefill call with real routing (a replay of a model's recorded routing, [chapter 6](06-experiments.md)), 179 of the 256 experts got rows, between 1 and 148 each.

## The device in four numbers

The device is an AMD Instinct MI355X.

| number | what it is | where it returns |
|---|---|---|
| 256 | compute units; Z-MoE runs one workgroup (256 threads) on each | the grid, chapter 2 |
| 8 | dies (XCDs) of 32 compute units, each with its own L2 cache | weights shared inside an XCD, chapter 4 |
| 4 | SIMDs per compute unit, each with one matrix unit; a workgroup runs one wavefront of 64 lanes on each | the sweeps, chapter 3 |
| 16 | clock ticks for which a matrix instruction (MFMA) holds its matrix unit | the shadow schedule, chapter 3 |

For readers who come from CUDA, the words map as follows.

| here | in CUDA |
|---|---|
| workgroup | thread block |
| wavefront (64 lanes) | warp |
| compute unit | streaming multiprocessor (SM) |
| local memory (LDS) | shared memory |
| a launch with its grid | a kernel launch with its grid of blocks |
| XCD | no counterpart: one of 8 dies, each with its own L2 cache |

## How the existing kernel is built

The baseline throughout is FlyDSL's two-stage MoE kernel, `moe_2stage_a16wmix`, at its best configuration (chapter 6 says how we found it). A call is at least three launches: a sorter that groups the token rows by expert, then two kernels. The first computes gate and up with the activation and stores the intermediate. The second computes down and combines each token's k experts into y with atomic adds.

Both kernels are tile-centric: the work is cut into tiles, and a workgroup computes one whole tile. The sorter pads every expert's rows to whole row blocks. The baseline's tile is one row block of one expert, times a block of neurons in the first kernel or a block of output columns in the second, and a workgroup computes it over the full reduction dimension. So the grids are large and the workgroups short: 10,240 + 35,840 workgroups at 4,096 balanced tokens. Cutting outputs has a property that chapter 2 comes back to: a finer grid leaves no partial output in memory, because the workgroups of the first kernel store disjoint blocks of the intermediate and those of the second add straight into y.

## How to read the numbers

From here on a number is read by these conventions. They are defined here and in the [glossary](glossary.md#measuring), and the other chapters only point back.

| in the text | what it means |
|---|---|
| a ratio | Z-MoE's time over the baseline's in the same run, the baseline at its best configuration. Below 1 is faster: "0.82 of the baseline's time". |
| held timing | Each kernel of a comparison is called back to back for 6 s, all of them in one run on one GPU, and the ratio is formed from the mean times ([chapter 6](06-experiments.md)). A ratio without another label comes from held timing. |
| systems A and B | The two clusters of MI355X we measured on. A number carries its letter, and no ratio mixes them. |
| the first system | A third cluster, the one the work started on and ran on until day 5. A number from it says so. |
| not counted (n.c.) | A hold whose mean time was an artifact of the hold: we report no time and no ratio for it. Five holds of the runs of record are not counted, so for the default build the 25 standard workload points give counts "of 23" on A and "of 22" on B. |
| queued | 58 calls per device synchronize, as a serving engine issues them. Held timing otherwise synchronizes after every call. |
| a traced launch, a stamped build | A thread trace records one launch, and a stamped build stores a clock reading in every workgroup. Both show the structure of a call, and neither is a timing. |
| computed | A number that follows from a model or from other measurements. Every other number is measured. |

## What that costs, measured

On system B we traced one launch of each kernel at 4,096 balanced tokens, 32 of the 256 compute units, and counted matrix instructions ([results/matrix_units_summary.csv](../results/matrix_units_summary.csv)). Z-MoE and the baseline issue the same matrix work: 172,032 matrix instructions on every [matrix unit](glossary.md#the-layer-and-the-device), 114,688 for gate and up and 57,344 for down. The baseline's compute units are occupied (a compute unit holds no workgroup for 2 % of the first kernel's span and 1 % of the second's). Its loss is inside them. A SIMD holds 1.96 wavefronts in the first kernel and 3.91 in the second, they share the SIMD's one matrix unit, and that unit is busy 56 % of the time in the first kernel and 54 % in the second. Z-MoE's matrix units are busy 75 % of the call, and 83 % of the time before the sum at the end begins.

A bubble, the word in the repository's full name (Zero-Bubble Mixture-of-Experts), is a clock tick in which a matrix unit has nothing to do. Zero is the goal the name states. The kernel does not reach it: its matrix units have nothing to do in 17 % of the ticks before the sum begins ([chapter 6](06-experiments.md)).

<p align="center">
  <img src="fig/bubbles.gif" width="720" alt="Two lanes of 32 compute units over time: the baseline's matrix units are busy a little over half of the time across its two kernels, whose traced launches span 2,799 microseconds over all compute units; Z-MoE's are nearly full with short notches between passes and go idle for the final sum, and its traced launch spans 2,191 microseconds.">
  <br>
  <sub><b>Figure 1.1.</b> The same 172,032 matrix instructions per matrix unit: the baseline's units are busy 56 % and 54 % of the time in its two kernels, Z-MoE's 75 % of the call (thread traces of one launch each on system B). Drawn by <a href="anim/bubbles.py"><code>docs/anim/bubbles.py</code></a>.</sub>
</p>

Over all compute units the traced launches span 2,799 µs for the baseline (1,846 + 953 for its two kernels, without the gap between its launches) and 2,191 µs for Z-MoE. The busy shares do not multiply out to a speed. The claim is the held timing of the same call on the same system: 2,200 µs against the baseline's 2,679 µs, which is 0.821 of the baseline's time ([results/table_of_record.csv](../results/table_of_record.csv)). Z-MoE takes less time although it moves 1.45 times the baseline's bytes between the L2 caches and memory ([results/bytes.csv](../results/bytes.csv)), and [chapter 4](04-where-the-time-goes.md) counts those bytes.

## The idea on six tiles

[Stream-K](https://arxiv.org/abs/2301.03598)'s remedy for GEMM is to give every processor an equal share of the work, where a tiled kernel gives it whole tiles. Take six tiles, each one expert and a block of 64 of its token rows, whose real rows fill 4, 1, 1, 2, 1 and 3 of their four 16-row blocks. The planner in [zmoe/plan.py](../zmoe/plan.py) prices them at 43, 32, 32, 35, 32 and 38 cost blocks ([examples/04_read_a_plan.py](../examples/04_read_a_plan.py) prints both schedules below once the package is installed with `pip install -e .`). Handed out in turn as whole tiles, four workgroups get 75, 70, 32 and 35 blocks, and the call lasts as long as the 75. Laid end to end and cut into equal shares, the same work is 53, 54, 52 and 53.

<p align="center">
  <img src="fig/schedule.png" width="720" alt="Two schedules of the same six tiles on four workgroups, one lane per workgroup with cost to the right: whole tiles handed out in turn leave two lanes less than half full, equal shares of one line fill all four.">
  <br>
  <sub><b>Figure 1.2.</b> Six tiles on four workgroups: whole tiles in turn give 75, 70, 32 and 35 cost blocks, one line cut into equal shares gives 53, 54, 52 and 53 (the planner's cost blocks, not a timing). Drawn by <a href="anim/schedule.py"><code>docs/anim/schedule.py</code></a>.</sub>
</p>

The tuned baseline is far better than tiles in turn: the baseline's tiles are small, there are tens of thousands of them, and its compute units stay occupied, as Figure 1.1 shows. Figure 1.2 shows the idea; it is not the measured gap.

## What we set out to build

We fixed five rules on day 1, before anything ran.

1. One compute kernel, launched once per call (above 256 tokens a small plan kernel runs before it; chapter 2).
2. Any grid size: the number of workgroups is an argument, and every value gives a correct y.
3. Work laid end to end maps back to its tiles by arithmetic, without a search or a table.
4. No atomics.
5. No waiting during the work. The only time outside it is the sum of the partial outputs, at the end of a workgroup.

Held against the baseline at its best configuration, Z-MoE takes 0.94 to 0.97 of its time at the standard prefill points from 512 to 3,072 tokens of recorded routing, 0.88 at one token of decode and 0.81 at 4,096 balanced tokens. Those are system A's ratios, and B is within 0.02 on each point that is counted. Of the 23 standard points that are counted on A it wins 15, ties 1 and loses these seven; [chapter 6](06-experiments.md) has every row and names the two points that are not counted.

| the seven losses on system A | tokens | of the baseline's time |
|---|---|---|
| decode, real routing | 16 and 64 | 1.05 and 1.10 |
| uniform routing (every token draws its k experts at random) | 16, 256 and 512 | 1.01, 1.05 and 1.06 |
| balanced routing (every expert the same number of rows) | 256 and 1,024 | 1.03 and 1.05 |

## Read next

- [2. The idea](02-the-idea.md): the cut by arithmetic, on a call small enough to check by hand.
- [6. Experiments](06-experiments.md): every standard point against the baseline, wins and losses, and how held timing works.

---
<p align="right"><a href="../README.md">&larr; previous</a> &nbsp;|&nbsp; <a href="README.md">Contents</a> &nbsp;|&nbsp; <a href="02-the-idea.md">next &rarr;</a></p>
