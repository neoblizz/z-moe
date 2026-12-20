[Z-MoE](../README.md) / [Chapters](README.md) / Glossary

# Glossary

The words of the chapters, one or two lines each, alphabetical inside four groups. Five of them carry the algorithm, and Figure G.1 points at them on a plan that [zmoe/plan.py](../zmoe/plan.py) computes.

<p align="center">
  <img src="fig/words.png" width="720" alt="A work line of 256 units in eight tiles, cut into six ranges, with one tile, one unit, one piece, one slab and one reducer labeled.">
  <br>
  <sub><b>Figure G.1.</b> Tile, unit, piece, slab and reducer on one plan: one token, its eight experts, six workgroups. Drawn by <a href="anim/words.py"><code>docs/anim/words.py</code></a>.</sub>
</p>

## The layer and the device

| word | meaning |
|---|---|
| bf16 | bfloat16, the 16-bit floating-point format of x, h and y. |
| compute unit | The processor a workgroup runs on. An MI355X has 256, each with 4 SIMDs and its own local memory. |
| die (XCD) | One of 8 dies of 32 compute units, each with its own L2 cache. Launch ids go to the XCDs round-robin: launch id i runs on XCD i mod 8. |
| E, H, I, M | Experts of the layer; hidden width; intermediate width; tokens in a call. DeepSeek-V3's shape is E 256, k 8, H 7,168, I 2,048. |
| gate, up, down | The three products of an expert: two projections of x into the intermediate space and one back. The activation multiplies silu(gate) with up. |
| k | Experts per token, and nothing else: the slices of a tile in the grid rule are s. (A K step is a step of a sweep; see the next group.) |
| local memory (LDS) | Memory shared by the wavefronts of a compute unit, 160 KB. It holds the ring and the staged operand of a sweep. |
| matrix instruction (MFMA) | The matrix multiply-accumulate instruction. It holds a matrix unit for 16 ticks. |
| matrix unit | The part of a SIMD that executes matrix instructions: one per SIMD, four per compute unit. |
| MoE layer call | Gate and up, the activation, down and the top-k combine for M tokens. |
| MXFP4 | The weight format: 4-bit codes with one 8-bit scale per 32 elements, converted to bf16 inside the kernel. |
| route | One token and one of its k experts, with a routing weight. |
| sc1 | A cache-policy bit of the device's buffer load and store instructions. The kernel stores its flags, progress words and slabs with it and reads them with `sc1` or non-temporal loads. The design assumes that such a load sees such a store on every XCD. |
| SIMD | One of the 4 execution units of a compute unit. It runs wavefronts and has one matrix unit. |
| tick | One clock cycle, as a thread trace counts it. |
| wavefront | 64 lanes that execute one instruction stream on one SIMD. |
| workgroup | The unit of launch: 256 threads, which are 4 wavefronts on one compute unit. |

## The kernel's objects

| word | meaning |
|---|---|
| channel exponent | Fast variant: a power of two per expert and output channel, taken from the weights, that evens out the channels of a slot. |
| default, fast | The two variants. The default's output bits have not changed since day 4. `fast=True` halves the partial outputs and changes two cuts, and gives other last bits. |
| flag | A word that a workgroup writes with a plain store when its slabs are complete. Reducers poll it. |
| h | The activated intermediate, silu(gate) times up, kept as bf16 in a scratch buffer of the workgroup between its two phases. |
| K step | One step of a sweep along its reduction dimension: 256 matrix instructions per wavefront at 4,096 balanced tokens. |
| pass | One sweep over the reduction dimension for one set of accumulators: a gate and up pass (at most 8, 6 or 4 units, by tile height) or a down pass (a group of output columns). |
| piece | The units of one tile that one workgroup owns. |
| progress word | Calls above 256 tokens: the number of 64-column groups of a slab that are stored, published once per down pass. |
| q15 | Fast variant: partial outputs as 16-bit values, 15 bits each and one exponent shared by the 8 values of a slot. |
| real row block | A 16-row block of a tile that holds real token rows. Only these are computed. |
| reducer | A workgroup that sums slabs into y at the end of its own work. The reducers are the last launch ids of the grid, at most 256 and at most one per 64-byte line of y. |
| ring | The slots in local memory through which a sweep streams its weights, loaded two K steps ahead. |
| slab | The private partial output of a piece: its tile's rows by H columns in fp32 (q15 in the fast variant). |
| slot | In q15: four adjacent columns of the even 16-column block and the same four of the odd block of the pair, 8 values that share one exponent. The text has three other, everyday uses: the 16-tick slot of a matrix instruction, a slot of the ring, and a token's top-k slot, the place of an expert among the token's k. |
| tile, tile height | An expert and a block of the token rows routed to it. The block is 16, 32, 64 or 128 rows high. |
| unit | 64 neurons of one tile, with gate, up and down. A tile has I / 64 units, 32 at I = 2,048. |
| work line | The units of all tiles in tile order. Unit u is slice u mod 32 of tile u div 32. |

## The schedule

| word | meaning |
|---|---|
| aligned grid | Every tile cut into s equal slices, one workgroup per slice: rank w owns slice w mod s of tile w div s. The other workgroups own nothing. |
| column frontier | Reducers sum the columns that the progress words report as stored, before the pieces end. |
| cost block, cost line | The planner's unit of cost (a tile with one real row block is 32); the tiles laid end to end by cost. |
| cut | The contiguous range of the work line that each rank owns: the units from `cut[w]` to `cut[w + 1]`. |
| cut by work | The cut along the cost line, each cut snapped to a tile boundary where that is nearer than a seam is worth. |
| direct plan | Calls of 256 tokens or fewer: the compute kernel plans by itself from the top-k ids, and the call is one launch. |
| equal-unit cut | `cut[w] = w * T // g` for T units on g ranks. |
| even layout | What the default build does so that an expert's tiles are in step: the rows of a hot expert are dealt evenly over its tiles, 66 rows as 33 + 33 where the sorter lays 64 + 2. It applies to aligned calls in the 32- and 64-row builds. |
| grid (g), grid rule | The number of workgroups launched; the test that decides whether a call is aligned. Its constants, SEAM = 24 among them, are fits to measurements of the first system. |
| hot expert | An expert with more rows than one tile. |
| in step | The property: two tiles of one expert sweep at the same speed and share its weight stream, so that the second reads the weights from the XCD's cache. |
| kernel's own grid | The grid of a call that passes none: 256 workgroups are launched, one per compute unit, and the grid rule decides how many of them work. |
| launch id, rank | A workgroup's index in the launch; its position on the work line. Launch ids go to the XCDs round-robin, launch id i on XCD i mod 8. With r workgroups at work its rank is x (r div 8) + min(x, r mod 8) + i div 8 for x = i mod 8, so consecutive ranks sit on one XCD. |
| lock-step row pieces | Fast variant, 64-row build: the stronger form of in step. An expert that holds several shares of work is cut by rows into whole pieces on consecutive ranks of one XCD, which start the same weight stream together. |
| reduction | The sum of the slabs into y. A workgroup waits only here. |
| seam | A cut inside a tile. It costs one more slab and one more set of down passes. |
| shadow, shadow schedule | The 16 ticks in which a matrix instruction holds its matrix unit and other instructions can issue; the placement of everything else in those ticks. |
| sorter plan | Calls above 256 tokens: a plan kernel sorts the rows by expert and writes the tiles and the cut, then the compute kernel is launched. |
| tail | The time between the mean and the last end of work, when the device is no longer full. |

## Measuring

| word | meaning |
|---|---|
| 4,096 balanced tokens | One of the standard points: 4,096 tokens at DeepSeek-V3's layer shape with balanced routing, in which every expert gets exactly 128 rows and every workgroup owns one whole tile. The routing is synthetic, and it is the best case for an equal cut. Its key in the data is `showcase`. |
| A/A, resolution | The same build twice in one run; how far the ratio of the two is from 1 (about 0.3 % on a mean on system B). |
| baseline | FlyDSL's two-stage MoE kernel `moe_2stage_a16wmix`, always at its best configuration. |
| bubble | A clock tick in which a matrix unit has nothing to do. Zero is the goal in the repository's name; the kernel's matrix units have nothing to do in 17 % of the ticks of the work phase, the time before the sum at the end begins (chapter 6). |
| correctness matrix | 350 rows of shape, routing and grid, checked per element against an fp64 reference. PASS(ties) marks a row whose elements outside the tolerance are all rounding ties of h at bf16. |
| computed | A number that follows from a model or from other measurements. Every other number is measured. |
| counted bytes | Bytes that pass between the L2 caches and memory, from hardware counters. |
| day 1 to day 10 | The days of the work. Days 1 to 8 built and measured the kernel; days 9 and 10 are the release check, in which the scripts of `benchmarks/` and the tests ran from the published tree. |
| draw | One routing sample. A hold rotates 8. |
| EXEC, STALL, WAIT, IDLE | The states a thread trace gives a wavefront. STALL means the next instruction could not be issued yet, which a saturated matrix unit shows too. |
| held timing, hold, arm | A hold is one build called back to back for 6 s. All builds of a comparison (its arms) are held in one run, on one GPU and in one memory arena, and ratios are formed by mean. |
| in-kernel timestamps, stamped build | Clock readings that every workgroup stores; a build that stores them. A stamped build shows structure, not timing. |
| kernel states | The named states of the kernel: `zmoe-final` (day 4), `zmoe-r11` (day 5), `zmoe-r13`, `zmoe-r13b` and `zmoe-r13c` (day 6), `zmoe-r14` and `zmoe-r14b` (day 8). The default build gives the same output bits in all of them. |
| not counted (n.c.) | A hold whose mean time was an artifact of the hold and not a property of the kernel held. We report no time and no ratio for such a hold. Five holds of the runs of record are not counted (chapter 6). |
| output bits | One hash (SHA-256) over the outputs of 94 reference calls. |
| ratio | Z-MoE's time over the baseline's in the same run. Below 1 is faster. |
| standard points | The 25 workload points of the table of record: 7 with real prefill routing, 4,096 balanced tokens, 5 with real decode routing, 9 uniform and 3 balanced. |
| synchronized, queued | One device synchronize per call; 58 calls per synchronize, as a serving engine issues them. |
| systems A and B, the first system | Two clusters of MI355X, the systems of the table of record; the system the work started on, which we worked on until day 5. No ratio mixes two systems. |
| thread trace, traced launch | A record, per instruction, of what each wavefront does in every tick, taken of one launch. A traced launch is not a timing. |
| win, tie, loss | A ratio is a win or a loss when it is further from 1 than max(0.01, 2 \|A/A - 1\|), and a tie otherwise. |
| workload points | `m64dec`: 64 tokens with real decode routing. `m1024real`: real prefill routing. `m512uni`: uniform routing. `m256bal`: balanced routing, every expert the same number of rows. `showcase`: the data key of 4,096 balanced tokens (the first entry of this group). |

## Read next

- [2. The idea](02-the-idea.md): tile, unit, piece, slab and reducer with their arithmetic.
- [6. Experiments](06-experiments.md): the words of the last group at work.

---
<p align="right"><a href="09-reproduce.md">&larr; previous</a> &nbsp;|&nbsp; <a href="README.md">Contents</a> &nbsp;|&nbsp; <a href="../README.md">next &rarr;</a></p>
