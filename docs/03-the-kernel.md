[Z-MoE](../README.md) / [Chapters](README.md) / 3. The kernel

# 3. One workgroup, three products, and a sum without atomics

A workgroup's matrix unit is busy 95 % of a gate and up sweep, and the sum at the end needs no atomic. The code is [zmoe/kernel/zmoe.py](../zmoe/kernel/zmoe.py); [zmoe/sketch.py](../zmoe/sketch.py) runs the same schedule in plain torch.

The call we trace in this chapter is 4,096 tokens with balanced routing, in which every expert gets exactly 128 rows: synthetic, and the best case for an equal cut. Systems A and B, the first system, held timing, a traced launch and a stamped build are defined in [chapter 1](01-the-problem.md#how-to-read-the-numbers).

## From x to a slab: what a workgroup does with a piece

[Chapter 2](02-the-idea.md) gave every workgroup a range of the work line. The workgroup takes the [pieces](glossary.md#the-kernels-objects) of its range one after the other and runs two phases on each.

The first phase is gate and up: `h = silu(X Wg^T) * (X Wu^T)` for the piece's neurons and the tile's token rows X. One [pass](glossary.md#the-kernels-objects) covers as many units as the accumulator registers hold (8 for tiles of 16 and 32 rows, 6 for 64 rows, 4 for 128 rows), so a whole tile of 32 units takes 4, 4, 6 or 8 passes. Each pass ends with the activation and stores h as bf16 to a scratch buffer that only this workgroup reads.

The second phase is down. The piece's neurons are now the reduction dimension, h is the left operand, and the output is all H columns of the tile's rows: at H = 7,168 that takes 7 passes for tiles of 16 and 32 rows, 8 for 64 rows and 14 for 128 rows. Each pass stores its fp32 result to the piece's [slab](glossary.md#the-kernels-objects).

<p align="center">
  <img src="fig/unit.gif" width="720" alt="Three matrices of one piece at 4,096 balanced tokens. Left: x, the tile's 128 rows, over the gate and up weights of 4 units, swept in 8 passes of 56 K steps. Middle: h, 32 units of 64 neurons, which stays in place with the down weights under it, swept in 16 K steps. Right: the piece's slab of 7,168 columns, filled in 14 passes of 512 columns. Below, to scale, a strip of one traced wavefront's 8 gate and up passes and 14 down passes.">
  <br>
  <sub><b>Figure 3.1.</b> A workgroup computes h for its own neurons, keeps it where it is and spends it in the down projection, so no piece waits for another. The matrices are not to scale; the pass strip is one traced wavefront at 4,096 balanced tokens, to scale. Drawn by <a href="anim/unit.py"><code>docs/anim/unit.py</code></a>.</sub>
</p>

At 4,096 balanced tokens every workgroup owns one whole 128-row tile. It sweeps the tile in [K steps](glossary.md#the-kernels-objects) of 128 along the reduction dimension, then stores its flag and takes its share of the sum.

| phase | passes | one pass computes | K steps per pass |
|---|---|---|---|
| gate and up | 8 | 4 units of gate and 4 of up: 128 rows by 512 columns | 56, across H = 7,168 |
| down | 14 | 512 output columns of the 128 rows | 16, across the 2,048 neurons |

The matrix instruction is `f32_16x16x32_bf16`: it multiplies 16 rows by 16 columns of bf16 over 32 of the reduction dimension and adds the result to a 16 by 16 accumulator in fp32. A pass of 128 rows by 512 columns has 256 accumulators, 64 per wavefront, and a K step of 128 is four instructions on each: 256 matrix instructions per wavefront. The weights stream through a ring in the compute unit's local memory (LDS), loaded asynchronously two K steps ahead, and the other operand (X or h) is staged there in chunks that the four wavefronts share. Those are 8 x 56 + 14 x 16 = 672 K steps of 256 matrix instructions: the 172,032 per matrix unit of chapter 1.

In the names of the plain-torch sketch, this is what the workgroup of rank `w` executes (`p` is the plan, `tokens[tile]` the token of each row of a tile):

```python
for tile, a, b in p.pieces(w):                 # the units [a, b) of one tile, in work-line order
    e = p.tiles[tile][0]                       # the tile's expert
    rows = x[tokens[tile]]                     # the tile's token rows, [rows, H]
    j = slice(a * 64, b * 64)                  # the neurons of the piece
    h = silu(rows @ gate[e, j].T) * (rows @ up[e, j].T)   # gate and up passes, fp32 accumulators
    h = bf16(h)                                # stored to this workgroup's scratch
    index = p.slab(tile, w)                    # tile + w: no other piece has this index
    slabs[index] = h @ down[e][:, j].T         # down passes, fp32, [rows, H]
store(flag[w])                                 # once the last slab store has drained
```

<sub>Steps 2 and 3 of `moe_ffn_sketch` in [zmoe/sketch.py](../zmoe/sketch.py), which runs as written here except that it computes gate and up in fp64 and has no flag.</sub>

## Everything else rides in the shadow of a matrix instruction

A matrix instruction holds its SIMD's matrix unit for 16 ticks. The wavefront can issue other instructions meanwhile, one issue cycle per 4 ticks. A K step of 256 matrix instructions therefore lasts at least 4,096 ticks, and what else it must do (weight loads into the ring, the conversion of 4-bit codes to bf16, staging loads, loop bookkeeping) costs nothing where it fits inside those shadows. The source places it there instruction by instruction. In the thread trace of the 4,096-token balanced call on system B ([results/trace_calibration.csv](../results/trace_calibration.csv)) a K step takes 4,314.0 ticks in the gate and up sweeps and 4,426.4 in the down sweeps: the matrix unit is busy 95 % and 93 % of the sweeps. On a SIMD, 91 % of the matrix instructions start exactly 16 ticks after the one before; in the baseline's two kernels 45 % and 62 % do.

<p align="center">
  <img src="fig/matrix-slots.png" width="720" alt="Top: one Z-MoE wavefront from launch to end, to scale: 8 gate and up passes and 14 down passes, with the gaps between them named: 7 activation gaps, a hand-over, 14 slab stores, and the flag and the sum at the end. Bottom: one matrix unit of each kernel over the same window of 16-tick slots. Z-MoE, inside a gate and up pass, starts a matrix instruction in 208 of the 216 slots; the baseline's first kernel, with 2 wavefronts on the unit, in 129 of them, and in none of the last 33.">
  <br>
  <sub><b>Figure 3.2.</b> Inside a sweep Z-MoE's matrix unit starts an instruction in nearly every 16-tick slot; most of its idle time is the gaps between passes, and most of those are slab stores (thread traces on system B). The lower part shows one matrix unit of each kernel over the same window of 216 slots: Z-MoE starts a matrix instruction in 208 of them, the baseline's first kernel in 129. Drawn by <a href="anim/matrix_slots.py"><code>docs/anim/matrix_slots.py</code></a>.</sub>
</p>

Most of what remains idle lies between the passes. Over the work phase the matrix units are idle 17 % of the ticks, 5 points inside the sweeps and 12 between them. The largest item is the store of each down pass to the slab: a burst of 20,715 ticks on average, of which 70 % is stores waiting for the store path.

At the first complete kernel (day 4, on the first system) the trace viewer drew 55 % of the work phase in its STALL color, and we read that as saturated matrix units with nothing to remove. On day 5 we counted matrix instructions there instead of colors: the units were busy 56 to 57 % of the wavefronts' ticks, and the largest single loss was 8 operand loads issued back to back behind the K-step barrier, 731 ticks per K step with the unit idle. With everything that is not a matrix instruction in a shadow, where such a load costs 8 to 13 ticks, the gate and up K step went from 5,573 to 4,560 ticks and the call to 0.934 to 0.937 of its former time, with the same output bits. [Chapter 6](06-experiments.md#what-the-thread-traces-show-and-what-they-do-not) calibrates what the STALL color does mean.

## The sum without atomics

A token routed to k experts receives contributions from at least k pieces, more where a tile is split. The baseline adds them into y with atomic adds, and we assumed at first that several writers per output row leave no other way. The other way is to give every writer its own memory: each piece stores to its own slab, numbered tile + [rank](glossary.md#the-schedule), so no two workgroups write the same bytes while they work. The one-token plan of chapter 2 has 12 slabs numbered 0 to 12; 6 stays empty, because the cut at unit 128 is a tile boundary.

That leaves one question: how a workgroup learns that another one's stores have landed. The device's buffer load and store instructions carry cache-policy bits, and `sc1` is one of them (`AUX_SC1` in [zmoe/kernel/dsl.py](../zmoe/kernel/dsl.py) is the value the kernel sets). What one workgroup stores for another in the same launch, a [flag](glossary.md#the-kernels-objects) or a slab, the kernel writes with plain stores under `sc1` and reads with `sc1` or non-temporal loads. The design assumes that such a load sees such a store on every die (XCD). So a workgroup stores a done flag once its last slab store has drained, and unless it is a reducer it exits. A test of this flag protocol on day 2, on the first system, counted 0 failures in 409.6 million handshakes.

The [reducers](glossary.md#the-kernels-objects) are the last launch ids of the grid, at most 256 of them and at most one per 64-byte line of y, and they sum slabs into y at the end of their own work. Ranks and launch ids are two numberings: launch ids go to the XCDs round-robin, launch id i on XCD i mod 8, and the ranks are numbered so that those of one XCD are consecutive ([chapter 2](02-the-idea.md) has the formula, `xcd_rank` in [zmoe/plan.py](../zmoe/plan.py) the code). Each reducer owns an equal share of the lines: the 224 lines of the one-token call go to six reducers as 38, 38, 37, 37, 37 and 37.

A reducer cuts its share into segments at the token rows. For a segment it needs the routes of the token: for each slot, the tile and the row of that tile where the token sits, and the ranks that wrote the tile. A token is row r of an expert when r earlier tokens are routed to that expert, and the layout of the expert's tiles turns r into a tile and a row. Nothing in a route depends on the workers, so a reducer makes the routes of its first segment before it polls the flags. Then it sums in fp32, a token's routes in slot order, with the routing weight applied there. Reducer `rho` executes:

```python
lo, hi = (32 * line for line in p.share(rho))  # its share of the lines of y, as flat columns
while lo < hi:
    t, c = divmod(lo, H)                       # the token row and the first column of the segment
    n = min(H - c, hi - lo)                    # to the end of the row or of the share
    acc = zeros(n)                             # fp32
    for s in range(K):                         # the token's routes in slot order
        if (t, s) in where:                    # a route to no expert has no entry and adds nothing
            tile, row = where[t, s]            # from p.place(expert, r): the token's row in the tile
            first, writers = p.writers(tile)   # the ranks that own units of the tile
            part = sum(slabs[p.slab(tile, w)][row, c : c + n] for w in range(first, first + writers))
            acc += topk_weights[t, s] * part   # the routing weight, applied once per route
    y[t, c : c + n] = acc                      # fp32 here; rounded to bf16 once, when y is returned
    lo += n
```

<sub>Step 4 of `moe_ffn_sketch` in [zmoe/sketch.py](../zmoe/sketch.py); `where` is filled in its step 1. The sketch rounds y to bf16 once at its return; the kernel's reducer rounds each segment as it stores it, which gives the same values.</sub>

On the device `where` is no table of the whole call. In a call of up to 256 tokens the tile and row of a route come from the plan that the workgroup built in local memory; above 256 they come from the sorter's position table, checked by reading the sorted ids back. The writers of a tile come from its slices on an aligned grid, from two divisions on the equal-unit cut, and otherwise from the plan's cut table (`red_routes` and `tile_writers` in the kernel). Every element of y is written once, by one workgroup, in an order the plan fixes.

<p align="center">
  <img src="fig/reduce.gif" width="720" alt="The work line of the one-token call: eight tiles cut into six ranks, with one flag under each rank. Below it twelve slabs, one per piece, with index tile plus rank from 0 to 12; index 6 is empty. Below that y as 224 lines of 64 bytes, split among six reducers as 38, 38, 37, 37, 37 and 37 lines; line 210 is marked as the sum of the 12 slabs in a fixed order.">
  <br>
  <sub><b>Figure 3.3.</b> Every piece writes a slab that only it writes, one plain flag per rank says when, and six reducers sum shares of 38 or 37 lines of y in a fixed order. This is the planner's plan for one token on six workgroups; no order of the flags was measured. Drawn by <a href="anim/reduce.py"><code>docs/anim/reduce.py</code></a>.</sub>
</p>

A fixed order gives the same bits in every run. Every row of the correctness matrix repeats bit for bit over its launches, and the default build's output over 94 reference calls has not changed since day 4. The baseline as we ran it, summing with atomic adds, gives an output that differs from run to run; it also has an epilogue that reduces without atomics, at 0 to 3 % more time. Our price is bytes: every slab is stored once and loaded once, which [chapter 4](04-where-the-time-goes.md) counts.

In calls above 256 tokens the reducers of the default build do not wait for their writers to finish. Every piece also publishes a progress word, the number of 64-column groups of its slab that are stored, with one plain store per down pass; a reducer takes its rows in blocks, polls the progress words of a block's writers and sums the columns that are there. This is the [column frontier](glossary.md#the-schedule). Its instructions and their order are the plain reducer's, so the bits are too. On the first system, on day 5, it brought real prefill calls of 2,048 and 4,096 tokens to 0.949 to 0.960 and 0.955 to 0.958 of their time.

Waiting happens only here, at the end of a workgroup. In a stamped build on system B, the compute units at 4,096 balanced tokens spend 88.4 % of their time on work, 9.13 % on the sum and 0.00 % waiting for flags. At 64-token decode it is 89.3 %, 1.03 % and 9.23 %, because there the workgroups end at different times.

### What the design assumes about the device

The design assumes five things about the device. Launch ids go to the XCDs round-robin: launch id i runs on XCD i mod 8, and the baseline's XCD swizzle assumes the same. An XCD starts its launch ids in order. A store under `sc1` is visible to `sc1` and non-temporal loads on every XCD. A read from local memory is complete only behind an explicit wait. The wavefronts of a workgroup do not advance together once their compute unit holds other wavefronts.

The first two carry the deadlock argument. Work never waits; only reducers do. They are the last launch ids, at most 32 per XCD, so every worker has started before the reducers of its XCD can fill it. If a flag wait still meets its deadline, the host relaunches the call or raises an error, and it never returns a partly written y; [chapter 6](06-experiments.md#limits-you-should-know-before-serving-with-it) says when that happens and what two processes on one GPU must pass.

## Small pieces at decode

At 1 to 4 tokens a piece is 1, 2 or 4 units, and such a call is bound by instructions more than by bytes: the general one-unit loop took 165 instructions per K step. Three special paths issue the same loads and matrix instructions per accumulator in the same order, so the bits stay. A one-unit gate and up sweep takes 4 K steps per loop iteration, at 72.5 instructions per K step. The down phase of a one-unit, one-row piece is a single chain. So is the down phase of an aligned 2- or 4-unit piece, with weights, scales and h in registers and with neither local memory nor a barrier. With them 1-token decode went from a loss to 0.881 of the baseline's time on system A and 0.894 on system B.

## The fast variant: half-size partial outputs and two cut levers

`fast=True` stores the partial outputs in 16 bits where the default stores 32. A down pass takes 8 values of its accumulators, four adjacent output channels in each of two adjacent 16-column blocks, rounds them to 15 bits each with one shared exponent and writes them in one 16-byte store: a slot. A reducer widens them back to fp32 and sums in the same order. The slabs are half the bytes and the last bits of y change: of the 94 reference calls, 12 keep the default's bits. One launch, no atomics and the same bits in every run stay as they are; bf16 weights are not affected, and calls below 27 tokens run the default build. The variant keeps the default's tolerance where the output channels inside a slot are of one scale, as in layers 3 to 59 of the sampled public DeepSeek-V3 checkpoint. On a layer like its last the op adds channel exponents by itself, and we do not claim the default's tolerance there. Real weights with real inputs were not run.

The flag is off by default, and it selects other builds of the same kernel. Where one of the two cut levers changes a plan, the order of the additions changes too.

| build | what the flag switches on | the whole variant: fast / default, A \| B |
|---|---|---|
| every MXFP4 build | q15 partial outputs, the slots of the paragraph above. The column frontier is not used | 4,096 balanced tokens: 0.951 \| 0.956 |
| 16-row build, where the grid rule does not align | shares of whole gate and up passes: rank w owns the units from w u to (w + 1) u, with u = 20 at 64-token decode | 64 tokens of real decode: 0.955 \| 0.962 |
| 64-row build (513 to 1,024 tokens) | lock-step row pieces: an expert with several shares of work is cut by rows into whole pieces on consecutive ranks of one XCD, which start its weight stream together. The rest is cut by work | 1,024 tokens of real prefill: 0.947 \| 0.937 |
| layers whose weights need it | channel exponents: one power of two per expert and output channel, taken from the weights and folded into a private copy of the down projection's scales. The reducers multiply back, which is exact | in force from 41 or 43 tokens |

The tolerance is the one of the correctness matrix, and what we measured against it is in [chapter 6](06-experiments.md#the-fast-variants-tolerance-probed-with-one-scaled-channel): the matrix passes with the default's counts, and a probe that scales one output channel by 8 to 64 times shows where q15 leaves the tolerance without exponents. We found the need for exponents late, on day 7, from that probe and then from a sample of 72 of the 14,848 experts of the checkpoint ([results/real_weights.csv](../results/real_weights.csv)).

## Read next

- [4. Where the time goes](04-where-the-time-goes.md): what these passes and stores cost, counted in bytes.
- [5. Using it](05-using-it.md): the torch module, and how to ask for the fast variant.

---
<p align="right"><a href="02-the-idea.md">&larr; previous</a> &nbsp;|&nbsp; <a href="README.md">Contents</a> &nbsp;|&nbsp; <a href="04-where-the-time-goes.md">next &rarr;</a></p>
