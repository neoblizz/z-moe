[Z-MoE](../README.md) / [Documentation](README.md) / Glossary

# Glossary

This glossary gives short definitions of the terms that the chapters use. The terms are divided into four groups and are in alphabetical order within each group. Five of them describe the algorithm itself, and Figure G.1 shows them on a plan computed by [zmoe/plan.py](../zmoe/plan.py).

<p align="center">
  <img src="fig/words.png" width="720" alt="A work line of 256 units in eight tiles is cut into six ranges, one for each workgroup. Below the line are a row of slabs and the output y, which is divided among the reducers. One tile, one unit, one piece, one slab and one reducer are marked, and each of the five words is printed with its definition.">
  <br>
  <sub><b>Figure G.1.</b> A tile, a unit, a piece, a slab and a reducer in the plan of a call with one token and its eight experts on six workgroups. Drawn by <a href="anim/words.py"><code>docs/anim/words.py</code></a>.</sub>
</p>

## Layer and Device

| Term | Definition |
|---|---|
| bf16 | bfloat16, the 16-bit floating-point format of x, h and y. |
| compute unit | The processor that a workgroup runs on. An MI355X has 256 compute units, each with 4 SIMDs and its own local memory. |
| die (XCD) | One of the 8 dies of the device, each with 32 compute units and its own L2 cache. Launch ids go to the XCDs round-robin, so launch id i runs on XCD i mod 8. |
| E, H, I, M | The number of experts of the layer, its hidden width, its intermediate width and the number of tokens in a call. DeepSeek-V3's shape is E = 256, k = 8, H = 7,168 and I = 2,048. |
| gate, up, down | The three products of an expert. Two of them are projections of x into the intermediate space and the third is a projection back. The activation multiplies silu(gate) with up. |
| k | The number of experts per token. The text uses k in this sense only. In the grid rule the number of slices of a tile is called s, and a K step (see the next group) is a step of a sweep. |
| local memory (LDS) | The 160 KB of memory that the wavefronts of a compute unit share. It holds the ring and the staged operand of a sweep. |
| matrix instruction (MFMA) | The matrix multiply-accumulate instruction. It holds a matrix unit for 16 ticks. |
| matrix unit | The part of a SIMD that executes matrix instructions. Every SIMD has one, so a compute unit has four. |
| MoE layer call | The computation of gate and up, the activation, down and the top-k combine for M tokens. |
| MXFP4 | The format of the weights, in which 4-bit codes have one 8-bit scale per 32 elements. The weights are converted to bf16 inside the kernel. |
| route | One token and one of its k experts, together with a routing weight. |
| sc1 | A cache-policy bit of the device's buffer load and store instructions. The kernel stores its flags, progress words and slabs with it and reads them with `sc1` or non-temporal loads, and the design assumes that such a load sees such a store on every XCD. |
| SIMD | One of the 4 execution units of a compute unit. It runs wavefronts and has one matrix unit. |
| tick | One clock cycle, as a thread trace counts it. |
| wavefront | A group of 64 lanes that execute one instruction stream on one SIMD. |
| workgroup | The unit of launch. It consists of 256 threads that run as 4 wavefronts on one compute unit. |

## Kernel Objects

| Term | Definition |
|---|---|
| channel exponent | In the fast variant, a power of two per expert and output channel that is taken from the weights and evens out the channels of a slot. |
| default, fast | The two variants of the kernel. The output bits of the default have not changed since day 4. With `fast=True` the kernel halves the partial outputs and changes two cuts, and the last bits of its output differ from the default's. |
| flag | A word that a workgroup writes with a plain store when its slabs are complete, and that the reducers poll. |
| h | The activated intermediate, silu(gate) times up, which a workgroup keeps as bf16 in a scratch buffer between its two phases. |
| K step | One step of a sweep along its reduction dimension. A K step is 256 matrix instructions per wavefront at 4,096 balanced tokens. |
| pass | One sweep over the reduction dimension for one set of accumulators. A gate and up pass covers at most 8, 6 or 4 units, depending on the tile height, and a down pass covers a group of output columns. |
| piece | The units of one tile that one workgroup owns. |
| progress word | In calls above 256 tokens, the number of 64-column groups of a slab that are stored. It is published once per down pass. |
| q15 | The format of the partial outputs in the fast variant. They are stored as 16-bit values, with 15 bits for each value and one exponent shared by the 8 values of a slot. |
| real row block | A 16-row block of a tile that holds real token rows. The kernel computes only these blocks. |
| reducer | A workgroup that sums slabs into y at the end of its own work. The reducers are the last launch ids of the grid, at most 256 of them and at most one per 64-byte line of y. |
| ring | The slots in local memory through which a sweep streams its weights, which are loaded two K steps ahead. |
| slab | The private partial output of a piece. It holds the rows of the piece's tile by H columns in fp32, or in q15 in the fast variant. |
| slot | In q15, the 8 values that share one exponent. They are four adjacent columns of the even 16-column block of a pair and the same four columns of the odd block. The text also uses the word in three everyday senses: the 16-tick slot of a matrix instruction, a slot of the ring, and the top-k slot of a token, that is, the place of an expert among the token's k. |
| tile, tile height | A tile is one expert and a block of the token rows routed to it. The block is 16, 32, 64 or 128 rows high, and this height is the tile height. |
| unit | A group of 64 neurons of one tile, with gate, up and down. A tile has I / 64 units, that is, 32 units at I = 2,048. |
| work line | The units of all tiles in tile order. Unit u is slice u mod 32 of tile u div 32. |

## Schedule

| Term | Definition |
|---|---|
| aligned grid | A grid on which every tile is cut into s equal slices with one workgroup per slice, so that rank w owns slice w mod s of tile w div s. The other workgroups own nothing. |
| column frontier | The scheme in which the reducers sum the columns that the progress words report as stored, without waiting for the pieces to end. |
| cost block, cost line | The planner measures cost in cost blocks, and a tile with one real row block costs 32 of them. The cost line is the tiles laid end to end by cost. |
| cut | The contiguous range of the work line that each rank owns. Rank w owns the units from `cut[w]` to `cut[w + 1]`. |
| cut by work | The cut along the cost line, in which each cut is snapped to a tile boundary where the boundary is nearer than a seam is worth. |
| direct plan | The plan of calls of 256 tokens or fewer. The compute kernel plans by itself from the top-k ids, so the call is one launch. |
| equal-unit cut | The cut `cut[w] = w * T // g` for T units on g ranks. |
| even layout | The layout that the default build uses so that the tiles of an expert are in step. It deals the rows of a hot expert evenly over its tiles (66 rows as 33 + 33 where the sorter lays 64 + 2) and applies to aligned calls in the 32- and 64-row builds. |
| grid (g), grid rule | The grid g is the number of workgroups launched, and the grid rule is the test that decides whether a call is aligned. The constants of the rule, SEAM = 24 among them, are fits to measurements of the first system. |
| hot expert | An expert with more rows than one tile holds. |
| in step | Two tiles of one expert are in step when they sweep at the same speed and share its weight stream, so that the second tile reads the weights from the XCD's cache. |
| kernel's own grid | The grid of a call that passes none. The kernel then launches 256 workgroups, one per compute unit, and the grid rule decides how many of them work. |
| launch id, rank | The launch id is the index of a workgroup in the launch. Launch ids go to the XCDs round-robin, so launch id i runs on XCD i mod 8. The rank is the position of the workgroup on the work line. With r workgroups at work, the rank of launch id i is x (r div 8) + min(x, r mod 8) + i div 8 for x = i mod 8, so consecutive ranks sit on one XCD. |
| lock-step row pieces | The stronger form of being in step, which the fast variant uses in the 64-row build. An expert that holds several shares of work is cut by rows into whole pieces on consecutive ranks of one XCD, and these pieces start the same weight stream together. |
| reduction | The sum of the slabs into y. It is the only place where a workgroup waits. |
| seam | A cut inside a tile. It costs one more slab and one more set of down passes. |
| shadow, shadow schedule | The shadow is the 16 ticks in which a matrix instruction holds its matrix unit and other instructions can issue. The shadow schedule is the placement of everything else in those ticks. |
| sorter plan | The plan of calls above 256 tokens. A plan kernel sorts the rows by expert and writes the tiles and the cut, and then the compute kernel is launched. |
| tail | The time between the mean end of work and the last end of work, when the device is no longer full. |

## Measurement

| Term | Definition |
|---|---|
| 4,096 balanced tokens | The standard point of 4,096 tokens at DeepSeek-V3's layer shape with balanced routing (key `showcase` in the data), in which every expert receives exactly 128 rows and every workgroup owns one whole tile. The routing is synthetic, and it is the best case for an equal cut. |
| A/A, resolution | A/A is the same build held twice in one run, and the resolution is how far the ratio of the two is from 1. On system B it is about 0.3 % on a mean. |
| baseline | FlyDSL's two-stage MoE kernel `moe_2stage_a16wmix`, always at its best configuration. |
| bubble | A clock tick in which a matrix unit has nothing to do. Zero bubbles is the goal in the repository's name. In the kernel the matrix units have nothing to do in 17 % of the ticks of the work phase, that is, the time before the sum at the end begins (chapter 6). |
| computed | A number that follows from a model or from other measurements. Every other number is measured. |
| correctness matrix | A set of 350 rows of shape, routing and grid, each checked per element against an fp64 reference. PASS(ties) marks a row whose elements outside the tolerance are all rounding ties of h at bf16. |
| counted bytes | The bytes that pass between the L2 caches and memory, as counted by hardware counters. |
| day 1 to day 10 | The days of the work. On days 1 to 8 we built and measured the kernel, and days 9 and 10 are the release check, in which the scripts of `benchmarks/` and the tests ran from the published tree. |
| draw | One routing sample. A hold rotates through 8 draws. |
| EXEC, STALL, WAIT, IDLE | The states that a thread trace gives a wavefront. STALL means that the next instruction could not be issued yet, and a saturated matrix unit shows this state too. |
| held timing, hold, arm | A hold is one build called back to back for 6 s. The builds of a comparison are its arms. In held timing all arms are held in one run, on one GPU and in one memory arena, and the ratios are formed by mean. |
| in-kernel timestamps, stamped build | In-kernel timestamps are clock readings that every workgroup stores, and a stamped build is a build that stores them. A stamped build shows the structure of a call and is not a timing. |
| kernel states | The named states of the kernel. They are `zmoe-final` from day 4, `zmoe-r11` from day 5, `zmoe-r13`, `zmoe-r13b` and `zmoe-r13c` from day 6, and `zmoe-r14` and `zmoe-r14b` from day 8. The default build gives the same output bits in all of them. |
| not counted (n.c.) | A hold whose mean time was an artifact of the hold and not a property of the kernel held. We report no time and no ratio for such a hold. Five holds of the runs of record are not counted (chapter 6). |
| output bits | A single SHA-256 hash over the outputs of 94 reference calls. |
| ratio | The time of Z-MoE divided by the time of the baseline in the same run. A ratio below 1 means that Z-MoE is faster. |
| standard points | The 25 workload points of the table of record. They are 7 points with real prefill routing, the point of 4,096 balanced tokens, 5 points with real decode routing, 9 with uniform routing and 3 with balanced routing. |
| synchronized, queued | In synchronized timing the device is synchronized once per call. In queued timing 58 calls are issued before each synchronization, as a serving engine issues them. |
| systems A and B, the first system | Systems A and B are the two clusters of MI355X on which the table of record was measured. The first system is the system on which we started the work, and we worked on it until day 5. No ratio mixes two systems. |
| thread trace, traced launch | A thread trace is a record of one launch that says, per instruction, what each wavefront does in every tick. A traced launch is not a timing. |
| win, tie, loss | A ratio is a win or a loss when it is further from 1 than max(0.01, 2 \|A/A - 1\|), and a tie otherwise. |
| workload points | `m64dec` is 64 tokens with real decode routing, `m1024real` has real prefill routing, `m512uni` has uniform routing and `m256bal` has balanced routing, in which every expert has the same number of rows. `showcase` is the data key of 4,096 balanced tokens, the first entry of this group. |

## See Also

- [2. The Idea](02-the-idea.md) introduces the tile, the unit, the piece, the slab and the reducer together with their arithmetic.
- [6. Experiments](06-experiments.md) uses the terms of the last group.

---
<p align="right"><a href="09-reproduce.md">&larr; previous</a> &nbsp;|&nbsp; <a href="README.md">Contents</a> &nbsp;|&nbsp; <a href="../README.md">next &rarr;</a></p>
