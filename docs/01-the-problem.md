[Z-MoE](../README.md) / [Documentation](README.md) / 1. The Problem

# 1. The Problem

We compare Z-MoE with an existing kernel, FlyDSL's [`moe_2stage_a16wmix`](https://github.com/ROCm/FlyDSL), which is the baseline in this repository. The baseline keeps its compute units occupied, but each of its matrix units is busy for a little over half of the time, even though two to four wavefronts share it. Each of these wavefronts keeps the matrix unit busy for 29 % of its own ticks in the first of the baseline's two kernels and for 14 % in the second. Z-MoE issues the same matrix instructions with one wavefront per matrix unit, and its matrix units are busy for 75 % of the call.

## The MoE Feed-Forward Layer

A Mixture-of-Experts (MoE) feed-forward layer holds E experts, each of which is a small gated MLP, and a router sends every token to k of them. For every token `t` of the M tokens in a call, the layer computes

$$
y_t = \sum_{e \in \mathrm{top}_k(t)} g_{te} W^{\mathrm{down}}_e \left( \mathrm{silu}\left(W^{\mathrm{gate}}_e x_t\right) \odot W^{\mathrm{up}}_e x_t \right)
$$

The computation consists of two projections of the hidden vector into the intermediate space (gate and up), an activation that multiplies them, a projection back (down), and the sum over the token's k experts with the routing weights `g`.

Every timing of record in this repository uses the layer shape of DeepSeek-V3, which has 256 experts and k = 8. The hidden width is H = 7,168 and the intermediate width is I = 2,048. In these timings the weights are in MXFP4 (4-bit codes and one 8-bit scale per 32 elements) and the activations are in bf16. The weights of one expert take 22.3 MiB.

The difficulty is that the tokens choose their experts. A call of M tokens has 8 M token rows to compute, and the router decides how these rows are spread over the experts. With balanced routing at 4,096 tokens every expert receives exactly 128 rows. This workload is synthetic, and it is the best case for an equal cut. By real routing we mean a replay of the routing that was recorded from a model, as [6. Experiments](06-experiments.md) describes. In one 576-token prefill call with real routing, 179 of the 256 experts received rows. Each of these experts received between 1 and 148 rows.

## The Device

The device is an AMD Instinct MI355X. Four of its numbers come up again in the later chapters. The table below lists them with the topic and the chapter in which each one is used.

| Number | Description | Topic |
|---|---|---|
| 256 | compute units; Z-MoE runs one workgroup (256 threads) on each | the grid, chapter 2 |
| 8 | dies (XCDs) of 32 compute units, each with its own L2 cache | weights shared inside an XCD, chapter 4 |
| 4 | SIMDs per compute unit, each with one matrix unit; a workgroup runs one wavefront of 64 lanes on each | the sweeps, chapter 3 |
| 16 | clock ticks for which a matrix instruction (MFMA) holds its matrix unit | the shadow schedule, chapter 3 |

For readers who are familiar with CUDA, the following table gives the corresponding terms.

| Term | CUDA equivalent |
|---|---|
| workgroup | thread block |
| wavefront (64 lanes) | warp |
| compute unit | streaming multiprocessor (SM) |
| local memory (LDS) | shared memory |
| a launch with its grid | a kernel launch with its grid of blocks |
| XCD | no counterpart: one of 8 dies, each with its own L2 cache |

## The Baseline Kernel

The baseline, `moe_2stage_a16wmix`, is FlyDSL's two-stage MoE kernel, and throughout this text we use it at its best configuration. Chapter 6 describes how we found this configuration. A call of the baseline takes at least three launches. A sorter first groups the token rows by expert, and two kernels follow. The first kernel computes gate and up with the activation and stores the intermediate. The second kernel computes down and combines the k experts of each token into y with atomic adds.

Both kernels are tile-centric, which means that the work is cut into tiles and a workgroup computes one whole tile. The sorter pads the rows of every expert to whole row blocks. In the first kernel a tile of the baseline is one row block of one expert times a block of neurons, and in the second kernel it is one row block of one expert times a block of output columns. A workgroup computes its tile over the full reduction dimension. As a result the grids are large and the workgroups are short. At 4,096 balanced tokens the grids of the two kernels have 10,240 and 35,840 workgroups.

When the outputs are cut, a finer grid leaves no partial output in memory, because the workgroups of the first kernel store disjoint blocks of the intermediate and the workgroups of the second kernel add directly into y. Chapter 2 comes back to this property.

## Terms and Conventions

From here on, the numbers in this text follow the conventions in the table below. We define them here and in the [Glossary](glossary.md#measurement), and the other chapters refer back to these definitions.

| Term | Definition |
|---|---|
| a ratio | The time of Z-MoE divided by the time of the baseline in the same run, with the baseline at its best configuration. A ratio below 1 means that Z-MoE is faster. We write a ratio in the form "0.82 of the baseline's time". |
| held timing | Each kernel of a comparison is called back to back for 6 s, all of them in one run on one GPU, and the ratio is formed from the mean times (see [6. Experiments](06-experiments.md)). A ratio without another label comes from held timing. |
| systems A and B | The two clusters of MI355X on which we measured. The text says which system each number comes from, and no ratio is formed across the two systems. |
| the first system | A third cluster, on which the work started and ran until day 5. A number that comes from this system is marked as such. |
| not counted (n.c.) | A hold whose mean time was an artifact of the hold: we report no time and no ratio for it. Five holds of the runs of record are not counted, so for the default build the 25 standard workload points give counts "of 23" on A and "of 22" on B. |
| queued | 58 calls per device synchronize, as a serving engine issues them. Held timing otherwise synchronizes after every call. |
| a traced launch, a stamped build | A thread trace records one launch, and a stamped build stores a clock reading in every workgroup. Both show the structure of a call and are not timings. |
| computed | A number that follows from a model or from other measurements. Every other number is measured. |

## Matrix-Unit Utilization

On system B we traced one launch of each kernel at 4,096 balanced tokens, on 32 of the 256 compute units, and counted the matrix instructions ([results/matrix_units_summary.csv](../results/matrix_units_summary.csv)). Z-MoE and the baseline do the same matrix work. In Z-MoE as in the baseline, every [matrix unit](glossary.md#layer-and-device) executes 172,032 matrix instructions, of which 114,688 are for gate and up and 57,344 are for down.

The compute units of the baseline are occupied. A compute unit is without a workgroup for only 2 % of the first kernel's span and 1 % of the second's. The baseline's loss is inside the compute units, where a SIMD holds 1.96 wavefronts in the first kernel and 3.91 in the second. These wavefronts share the SIMD's one matrix unit, and that unit is busy for 56 % of the time in the first kernel and for 54 % in the second. In Z-MoE the matrix units are busy for 75 % of the call, and for 83 % of the time before the final sum begins.

We call a clock tick in which a matrix unit has nothing to do a bubble, which is where the name Zero-Bubble Mixture-of-Experts comes from. Zero bubbles is the goal and we have not reached it. In the current kernel the matrix units are idle for 17 % of the ticks before the final sum begins (see [6. Experiments](06-experiments.md)).

<p align="center">
  <img src="fig/bubbles.gif" width="720" alt="Animation of two lanes of 32 compute units over time, one lane for the baseline and one for Z-MoE. The matrix units of the baseline are busy for a little over half of the time across its two kernels, whose traced launches span 2,799 microseconds over all compute units. The lane of Z-MoE is nearly full, with short notches between passes, and its matrix units go idle for the final sum. Its traced launch spans 2,191 microseconds.">
  <br>
  <sub><b>Figure 1.1.</b> Matrix-unit activity over time while the baseline and Z-MoE execute the same 172,032 matrix instructions per matrix unit at 4,096 balanced tokens, from thread traces of one launch of each kernel on system B. The matrix units are busy for 56 % and 54 % of the time in the two kernels of the baseline and for 75 % of the call in Z-MoE. Drawn by <a href="anim/bubbles.py"><code>docs/anim/bubbles.py</code></a>.</sub>
</p>

Over all compute units the traced launches span 2,799 µs for the baseline and 2,191 µs for Z-MoE. The span of the baseline is the sum of its two kernels, 1,846 µs and 953 µs, and does not include the gap between its launches. The busy shares do not give a speed, so the result that we claim is the held timing of the same call on the same system. In that timing the baseline takes 2,679 µs and Z-MoE takes 2,200 µs, which is 0.821 of the baseline's time ([results/table_of_record.csv](../results/table_of_record.csv)). Z-MoE takes less time although it moves 1.45 times as many bytes as the baseline between the L2 caches and memory ([results/bytes.csv](../results/bytes.csv)). These bytes are counted in [4. Where the Time Goes](04-where-the-time-goes.md).

## A Small Example

For GEMM, [Stream-K](https://arxiv.org/abs/2301.03598) gives every processor an equal share of the work, whereas a tiled kernel gives every processor whole tiles. As an example we take six tiles. Each tile is one expert and a block of 64 of its token rows, that is, four blocks of 16 rows. The table below gives, for each tile, the number of its blocks that hold real rows and the number of cost blocks that the planner in [zmoe/plan.py](../zmoe/plan.py) assigns to it.

| Tile | Real row blocks | Cost blocks |
|---|---|---|
| 0 | 4 | 43 |
| 1 | 1 | 32 |
| 2 | 1 | 32 |
| 3 | 2 | 35 |
| 4 | 1 | 32 |
| 5 | 3 | 38 |

If the tiles are handed out whole and in turn to four workgroups, the workgroups receive 75, 70, 32 and 35 cost blocks. The call then lasts as long as the largest share of 75 cost blocks. If the same work is laid end to end and cut into four equal shares, the workgroups receive 53, 54, 52 and 53 cost blocks. After the package is installed with `pip install -e .`, [examples/04_read_a_plan.py](../examples/04_read_a_plan.py) prints both schedules.

<p align="center">
  <img src="fig/schedule.png" width="720" alt="Two schedules of the same six tiles on four workgroups, drawn with one lane per workgroup and the total cost of the workgroup at the end of its lane. Above the two schedules the six tiles lie on one line of cost blocks with three cut marks. When whole tiles are handed out in turn, two of the lanes are less than half full, and the idle part of a lane is dashed. When the line is cut into four equal shares, all four lanes are filled to nearly the same length.">
  <br>
  <sub><b>Figure 1.2.</b> Two schedules of the same six tiles on four workgroups, in the planner's cost blocks, which are not timings. Whole tiles handed out in turn give the workgroups 75, 70, 32 and 35 cost blocks, and one line of work cut into equal shares gives them 53, 54, 52 and 53. Drawn by <a href="anim/schedule.py"><code>docs/anim/schedule.py</code></a>.</sub>
</p>

The tuned baseline is far better than the schedule of whole tiles in turn, because its tiles are small, there are tens of thousands of them, and its compute units stay occupied, as Figure 1.1 shows. Figure 1.2 illustrates the idea and does not show the gap that we measured.

## Design Goals

We fixed the following five rules on day 1, before anything ran.

1. There is one compute kernel, and it is launched once per call. Above 256 tokens a small plan kernel runs before it, as chapter 2 describes.
2. The kernel accepts any grid size. The number of workgroups is an argument, and the kernel returns a correct y for every value.
3. Work that is laid end to end maps back to its tiles by arithmetic, without a search or a table.
4. The kernel uses no atomics.
5. There is no waiting during the work. The only time outside the work is the sum of the partial outputs, which takes place at the end of a workgroup.

In held timing against the baseline at its best configuration, Z-MoE takes 0.94 to 0.97 of the baseline's time at the standard prefill points with real routing, from 512 to 3,072 tokens. It takes 0.88 of the baseline's time at one token of decode and 0.81 at 4,096 balanced tokens. These ratios are from system A, and those from system B are within 0.02 of them at each point that is counted. Of the 23 standard points that are counted on system A, Z-MoE wins 15, ties 1 and loses the seven in the table below. Every point has its row in [6. Experiments](06-experiments.md), which also names the two points that are not counted.

| Routing | Tokens | Time relative to the baseline |
|---|---|---|
| decode, real routing | 16 and 64 | 1.05 and 1.10 |
| uniform routing (every token draws its k experts at random) | 16, 256 and 512 | 1.01, 1.05 and 1.06 |
| balanced routing (every expert the same number of rows) | 256 and 1,024 | 1.03 and 1.05 |

## See Also

- [2. The Idea](02-the-idea.md) describes the cut by arithmetic on a call that is small enough to check by hand.
- [6. Experiments](06-experiments.md) reports every standard point against the baseline, the wins as well as the losses, and explains how held timing works.

---
<p align="right"><a href="../README.md">&larr; previous</a> &nbsp;|&nbsp; <a href="README.md">Contents</a> &nbsp;|&nbsp; <a href="02-the-idea.md">next &rarr;</a></p>
