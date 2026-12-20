[Z-MoE](../README.md) / [Documentation](README.md) / 3. The Kernel

# 3. The Kernel

This chapter describes what a workgroup executes between its launch and its exit, and how the partial outputs of the workgroups are summed into y at the end without atomic operations. In the call that we trace, the matrix unit of a workgroup is busy for 95 % of a gate and up sweep. The compute kernel is in [zmoe/kernel/compute.py](../zmoe/kernel/compute.py), with the switches of a build in [zmoe/kernel/config.py](../zmoe/kernel/config.py), and [zmoe/sketch.py](../zmoe/sketch.py) runs the same schedule in plain torch.

The call that we trace in this chapter has 4,096 tokens with balanced routing, in which every expert receives exactly 128 rows. Systems A and B, the first system, held timing, a traced launch and a stamped build are defined in [1. The Problem](01-the-problem.md#terms-and-conventions).

## The Work of One Workgroup

In the previous chapter, [2. The Idea](02-the-idea.md), every workgroup received a range of the work line. A workgroup takes the [pieces](glossary.md#kernel-objects) of its range one after the other and runs two phases on each piece.

The first phase is gate and up, which computes `h = silu(X Wg^T) * (X Wu^T)` for the neurons of the piece and the token rows X of the tile. One [pass](glossary.md#kernel-objects) covers as many units as the accumulator registers hold. This is 8 units for tiles of 16 and 32 rows, 6 units for tiles of 64 rows and 4 units for tiles of 128 rows. A whole tile of 32 units therefore takes 4, 4, 6 and 8 passes, respectively. Each pass ends with the activation and stores h as bf16 in a scratch buffer that only this workgroup reads.

The second phase is the down projection. The neurons of the piece are now the reduction dimension, h is the left operand, and the output is all H columns of the tile's rows. At H = 7,168 this takes 7 passes for tiles of 16 and 32 rows, 8 passes for tiles of 64 rows and 14 passes for tiles of 128 rows. Each pass stores its fp32 result to the [slab](glossary.md#kernel-objects) of the piece.

<p align="center">
  <img src="fig/unit.gif" width="720" alt="Animation of the three matrix products of one piece at 4,096 balanced tokens. On the left, x (the 128 rows of the tile) is drawn above the gate and up weights of 4 units, and the two are swept in 8 passes of 56 K steps. In the middle, h (32 units of 64 neurons) stays in place above the down weights, and the two are swept in 16 K steps. On the right, the slab of the piece has 7,168 columns and is filled in 14 passes of 512 columns. A strip below them shows, to scale, the 8 gate and up passes and the 14 down passes of one traced wavefront. The animation steps through the gate and up passes, after each of which the workgroup keeps h for the units of that pass, and then through the down passes.">
  <br>
  <sub><b>Figure 3.1.</b> The three matrix products of one piece (the matrices are not to scale) and the passes of one traced wavefront at 4,096 balanced tokens (to scale). A workgroup computes h for its own neurons, keeps it in place and uses it in the down projection, so no piece waits for another. Drawn by <a href="anim/unit.py"><code>docs/anim/unit.py</code></a>.</sub>
</p>

At 4,096 balanced tokens every workgroup owns one whole 128-row tile. It sweeps the tile in [K steps](glossary.md#kernel-objects) of 128 along the reduction dimension, then stores its flag and takes its share of the sum. The following table lists the passes of both phases.

| Phase | Passes | Products of one pass | K steps per pass |
|---|---|---|---|
| gate and up | 8 | 4 units of gate and 4 of up: 128 rows by 512 columns | 56, across H = 7,168 |
| down | 14 | 512 output columns of the 128 rows | 16, across the 2,048 neurons |

The matrix instruction is `f32_16x16x32_bf16`. It multiplies 16 rows by 16 columns of bf16 over 32 elements of the reduction dimension and adds the result to a 16 by 16 accumulator in fp32. A pass of 128 rows by 512 columns has 256 accumulators, and each wavefront holds 64 of them. A K step of 128 takes four instructions on each accumulator, which is 256 matrix instructions per wavefront. The weights stream through a ring in the local memory (LDS) of the compute unit, and they are loaded into this ring asynchronously, two K steps ahead. The other operand, X or h, is staged in the same local memory in chunks that the four wavefronts share. Both phases together are 8 x 56 + 14 x 16 = 672 K steps of 256 matrix instructions, which gives the 172,032 matrix instructions per matrix unit of chapter 1.

The workgroup of rank `w` executes the following code, which uses the names of the plain-torch sketch (`p` is the plan, and `tokens[tile]` is the token of each row of a tile):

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

<sub>These are steps 2 and 3 of `moe_ffn_sketch` in [zmoe/sketch.py](../zmoe/sketch.py). The sketch runs as written here, except that it computes gate and up in fp64 and has no flag.</sub>

## Instruction Scheduling

A matrix instruction holds the matrix unit of its SIMD for 16 ticks. During these ticks the wavefront can issue other instructions, at one issue cycle per 4 ticks. A K step of 256 matrix instructions therefore lasts at least 4,096 ticks. Everything else that the K step has to do (the weight loads into the ring, the conversion of the 4-bit codes to bf16, the staging loads and the loop bookkeeping) costs no additional time where it fits into the ticks during which a matrix instruction holds the unit. We call these ticks the shadow of the matrix instruction. The source places the other instructions into the shadows one by one, and we refer to this placement as the shadow schedule.

In the thread trace of the 4,096-token balanced call on system B ([results/trace_calibration.csv](../results/trace_calibration.csv)), a K step takes 4,314.0 ticks in the gate and up sweeps and 4,426.4 ticks in the down sweeps. The matrix unit is therefore busy for 95 % of a gate and up sweep and for 93 % of a down sweep. On a SIMD, 91 % of the matrix instructions start exactly 16 ticks after the previous one. In the baseline's two kernels, 45 % and 62 % of them do.

<p align="center">
  <img src="fig/matrix-slots.png" width="720" alt="The upper part shows one Z-MoE wavefront from launch to end, drawn to scale in ticks. It has 8 gate and up passes and 14 down passes, and the gaps between them are labeled as 7 activation gaps, a hand-over, 14 slab stores, and the flag and the sum at the end. The lower part shows one matrix unit of each kernel over the same window of 16-tick slots. Inside a gate and up pass, Z-MoE starts a matrix instruction in 208 of the 216 slots. The baseline's first kernel, with 2 wavefronts on the unit, starts one in 129 of the slots and in none of the last 33.">
  <br>
  <sub><b>Figure 3.2.</b> The passes of one Z-MoE wavefront from launch to end (upper part) and one matrix unit of each kernel over the same window of 216 slots of 16 ticks (lower part), from thread traces on system B. Inside a sweep the matrix unit of Z-MoE starts an instruction in nearly every slot (208 of the slots in this window, against 129 for the baseline's first kernel), and most of its idle time lies in the gaps between passes, most of which are slab stores. Drawn by <a href="anim/matrix_slots.py"><code>docs/anim/matrix_slots.py</code></a>.</sub>
</p>

Most of the idle time that remains lies between the passes. Over the work phase, which is the time before the final sum begins, the matrix units are idle for 17 % of the ticks. Of this share, 5 percentage points lie inside the sweeps and 12 between them. The largest part is the store of each down pass to the slab, which is a burst of 20,715 ticks on average. In 70 % of these ticks the store instructions are waiting for the store path.

When the kernel was first complete, on day 4 on the first system, the trace viewer drew 55 % of the work phase in its STALL color. We took this to mean that the matrix units were saturated and that nothing could be removed. On day 5 we counted the matrix instructions in the trace instead of the colors, and found that the matrix units were busy for 56 to 57 % of the wavefronts' ticks. The largest single loss was a group of 8 operand loads that were issued back to back behind the K-step barrier, during which the unit was idle for 731 ticks per K step. We then placed everything that is not a matrix instruction in a shadow, where such a load costs 8 to 13 ticks. With this change the gate and up K step went from 5,573 to 4,560 ticks. The call took 0.934 to 0.937 of its former time and gave the same output bits. The section on thread traces in [6. Experiments](06-experiments.md#thread-traces) calibrates what the STALL color means.

## Reduction without Atomics

A token that is routed to k experts receives contributions from at least k pieces, and from more where a tile is split. The baseline adds them into y with atomic adds, and at first we assumed that there was no other way when an output row has several writers. The alternative is to give every writer its own memory. Each piece stores to its own slab, whose index is tile + [rank](glossary.md#schedule), so no two workgroups write the same bytes while they work. The one-token plan of chapter 2 has 12 slabs with indices from 0 to 12. Index 6 stays empty because the cut at unit 128 is a tile boundary.

The remaining question is how a workgroup learns that the stores of another workgroup have landed. The buffer load and store instructions of the device carry cache-policy bits, and `sc1` is one of them (`AUX_SC1` in [zmoe/kernel/dsl.py](../zmoe/kernel/dsl.py) is the value that the kernel sets). Everything that one workgroup stores for another in the same launch (a [flag](glossary.md#kernel-objects) or a slab) is written with plain stores under `sc1` and read with `sc1` or non-temporal loads. The design assumes that such a load sees such a store on every die (XCD). A workgroup therefore stores a done flag once its last slab store has drained, and it exits unless it is a reducer. On day 2, on the first system, a test of this flag protocol counted 0 failures in 409.6 million handshakes.

The [reducers](glossary.md#kernel-objects) are the workgroups with the last launch ids of the grid. There are at most 256 of them and at most one per 64-byte line of y, and they sum the slabs into y at the end of their own work. Ranks and launch ids are two different numberings. Launch ids go to the XCDs round-robin, with launch id i on XCD i mod 8, and the ranks are numbered so that the ranks of one XCD are consecutive (the formula is in [2. The Idea](02-the-idea.md), and the code is `xcd_rank` in [zmoe/plan.py](../zmoe/plan.py)). Each reducer owns an equal share of the lines. In the one-token call, for example, the 224 lines go to six reducers as 38, 38, 37, 37, 37 and 37 lines.

A reducer cuts its share into segments at the token rows. For a segment it needs the routes of the token, that is, for each slot the tile and the row of that tile where the token sits, and the ranks that wrote the tile. A token is row r of an expert when r earlier tokens are routed to that expert, and the layout of the expert's tiles turns r into a tile and a row. Because nothing in a route depends on the workers, a reducer makes the routes of its first segment before it polls the flags. It then sums in fp32, taking the routes of a token in slot order and applying the routing weight in this sum. Reducer `rho` executes the following code:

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

<sub>This is step 4 of `moe_ffn_sketch` in [zmoe/sketch.py](../zmoe/sketch.py), and `where` is filled in its step 1. The sketch rounds y to bf16 once when it returns, whereas the kernel's reducer rounds each segment as it stores it, which gives the same values.</sub>

On the device, `where` is not a table of the whole call. In a call of up to 256 tokens, the tile and the row of a route come from the plan that the workgroup built in local memory. Above 256 tokens they come from the position table of the sorter and are checked by reading the sorted ids back. On an aligned grid the writers of a tile follow from its slices, on the equal-unit cut they follow from two divisions, and otherwise they come from the cut table of the plan (`red_routes` and `tile_writers` in the kernel). Each element of y is written once, by a single workgroup, and the plan fixes the order in which the slabs are summed.

<p align="center">
  <img src="fig/reduce.gif" width="720" alt="Animation of the reduction in the one-token call. At the top is the work line, which is eight tiles cut into six ranks, with one flag under each rank. Below it are twelve slabs, one per piece, whose index is tile plus rank and runs from 0 to 12, and index 6 is empty. Below the slabs, y is drawn as 224 lines of 64 bytes, which are split among six reducers as 38, 38, 37, 37, 37 and 37 lines. Line 210 is marked as the sum of the 12 slabs in a fixed order. In the animation the pieces first store to their slabs, then the flags are set, and then the reducers fill y.">
  <br>
  <sub><b>Figure 3.3.</b> The reduction without atomics in the planner's plan for one token on six workgroups (the order in which the flags are set was not measured). Every piece writes a slab that no other piece writes, one plain flag per rank reports when the slabs of that rank are complete, and six reducers sum shares of 38 or 37 lines of y in a fixed order. Drawn by <a href="anim/reduce.py"><code>docs/anim/reduce.py</code></a>.</sub>
</p>

Because the order is fixed, the output has the same bits in every run. Every row of the correctness matrix repeats bit for bit over its launches, and the output of the default build over 94 reference calls has not changed since day 4. The baseline as we ran it sums with atomic adds, and its output differs from run to run. It also has an epilogue that reduces without atomics, which takes 0 to 3 % more time. Z-MoE pays for its reduction in bytes, because every slab is stored once and loaded once. In the next chapter, [4. Where the Time Goes](04-where-the-time-goes.md), we count these bytes.

In calls above 256 tokens the reducers of the default build do not wait until their writers have finished. Every piece also publishes a progress word with one plain store per down pass. The word is the number of 64-column groups of its slab that are stored. A reducer takes its rows in blocks, polls the progress words of each block's writers and sums the columns that are already stored. We call this scheme the [column frontier](glossary.md#schedule). It issues the instructions of the plain reducer in the same order, so it gives the same bits. On day 5, on the first system, real prefill calls of 2,048 tokens took 0.949 to 0.960 of their previous time with the column frontier. For those of 4,096 tokens the range was 0.955 to 0.958.

A workgroup waits only in this reduction, at the end of its work. In a stamped build on system B, the compute units at 4,096 balanced tokens spend 88.4 % of their time on work, 9.13 % on the sum and 0.00 % waiting for flags. At 64-token decode the three shares are 89.3 %, 1.03 % and 9.23 %. The workgroups of that call wait longer for flags because they end at different times.

### Assumptions about the Device

The design assumes five things about the device:

- Launch ids go to the XCDs round-robin, so that launch id i runs on XCD i mod 8. The baseline's XCD swizzle assumes the same.
- An XCD starts its launch ids in order.
- A store under `sc1` is visible to `sc1` and non-temporal loads on every XCD.
- A read from local memory is complete only behind an explicit wait.
- The wavefronts of a workgroup do not advance together once their compute unit holds other wavefronts.

The argument that a single launch cannot deadlock rests on the first two assumptions. Only the reducers wait, and they wait at the end of their own work. They have the last launch ids, and there are at most 32 of them per XCD, so every worker has started before the reducers of its XCD can fill it. If a flag wait reaches its deadline anyway, the host relaunches the call or raises an error, and it never returns a partly written y. The section on limitations in [6. Experiments](06-experiments.md#limitations) describes when this happens and what two processes on one GPU must pass to the module.

## Small Pieces at Decode

At 1 to 4 tokens a piece has 1, 2 or 4 units, and such a call is limited by its instructions more than by its bytes. The general one-unit loop took 165 instructions per K step. The kernel therefore has three special paths, which issue the same loads and matrix instructions per accumulator in the same order as the general path, so the output bits do not change. The first path runs a one-unit gate and up sweep with 4 K steps per loop iteration, at 72.5 instructions per K step. The second runs the down phase of a one-unit, one-row piece as a single chain. The third does the same for an aligned 2- or 4-unit piece, with the weights, the scales and h in registers and with neither local memory nor a barrier. With these paths, 1-token decode went from a loss to 0.881 of the baseline's time on system A and to 0.894 on system B.

## The Fast Variant

With `fast=True` the kernel stores the partial outputs in 16 bits where the default stores 32. A down pass takes 8 values of its accumulators, which are four adjacent output channels in each of two adjacent 16-column blocks. It rounds each of them to 15 bits with one shared exponent and writes them in one 16-byte store. We call such a store a slot. A reducer widens the values back to fp32 and sums them in the same order.

The slabs then have half the bytes, and the last bits of y change. Of the 94 reference calls, 12 keep the bits of the default. The variant is still one launch without atomics, and it still gives the same bits in every run. The flag has no effect with bf16 weights, and calls below 27 tokens run the default build. The variant keeps the tolerance of the default where the output channels inside a slot are of one scale, as in layers 3 to 59 of our sample of the public DeepSeek-V3 checkpoint. On a layer like the last layer of that checkpoint the kernel's op adds channel exponents by itself, and we do not claim the tolerance of the default there. We did not run real weights with real inputs.

The flag is off by default, and it selects other builds of the same kernel, which the following table lists. Two of the changes in the table concern the cut, and where one of them changes a plan, the order of the additions changes too.

| Build | Change with the flag | Time of the whole variant, fast / default (A \| B) |
|---|---|---|
| every MXFP4 build | q15 partial outputs, the slots of the paragraph above. The column frontier is not used | 4,096 balanced tokens: 0.951 \| 0.956 |
| 16-row build, where the grid rule does not align | shares of whole gate and up passes: rank w owns the units from w u to (w + 1) u, with u = 20 at 64-token decode | 64 tokens of real decode: 0.955 \| 0.962 |
| 64-row build (513 to 1,024 tokens) | lock-step row pieces: an expert with several shares of work is cut by rows into whole pieces on consecutive ranks of one XCD, which start its weight stream together. The rest is cut by work | 1,024 tokens of real prefill: 0.947 \| 0.937 |
| layers whose weights need it | channel exponents: one power of two per expert and output channel, taken from the weights and folded into a private copy of the down projection's scales. The reducers multiply back, which is exact | in force from 41 or 43 tokens |

The tolerance is that of the correctness matrix, and [6. Experiments](06-experiments.md#tolerance-of-the-fast-variant) reports what we measured against it. The matrix passes with the same counts as for the default, and a probe that scales one output channel by 8 to 64 times shows where q15 leaves the tolerance without exponents. We found the need for exponents late, on day 7, first from this probe and then from a sample of 72 of the 14,848 experts of the checkpoint ([results/real_weights.csv](../results/real_weights.csv)).

## See Also

- [4. Where the Time Goes](04-where-the-time-goes.md) counts in bytes what these passes and stores cost.
- [5. Using Z-MoE from PyTorch](05-using-it.md) describes the torch module and how to ask for the fast variant.

---
<p align="right"><a href="02-the-idea.md">&larr; previous</a> &nbsp;|&nbsp; <a href="README.md">Contents</a> &nbsp;|&nbsp; <a href="04-where-the-time-goes.md">next &rarr;</a></p>
