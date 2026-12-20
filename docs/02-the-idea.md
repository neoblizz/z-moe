[Z-MoE](../README.md) / [Chapters](README.md) / 2. The idea

# 2. Equal work for every workgroup, by arithmetic

A workgroup finds the units it owns with one integer division on its own index, at any grid size, and a line cut for g workgroups splits at most g - 1 tiles. A finer grid is not free: every cut inside a tile adds a partial output, and every grid above the kernel's own is slower. The arithmetic is in [zmoe/plan.py](../zmoe/plan.py) and [zmoe/kernel/cut.py](../zmoe/kernel/cut.py), which need no GPU, and [examples/04_read_a_plan.py](../examples/04_read_a_plan.py) prints both plans of this chapter once the package is installed (`pip install -e .`).

Systems A and B, the first system, held timing and a stamped build are defined in [chapter 1](01-the-problem.md#how-to-read-the-numbers).

## The layer is one sum

Written one neuron at a time, a call of the layer computes

$$
y_t = \sum_{e \in \mathrm{top}_k(t)} g_{te} \sum_{j=1}^{I} \underbrace{W^{\mathrm{down}}_{e}[:, j]}_{\text{down}} \cdot \underbrace{\mathrm{silu}\left(w^{\mathrm{gate}}_{e,j} \cdot x_t\right)}_{\text{gate}} \cdot \underbrace{\left(w^{\mathrm{up}}_{e,j} \cdot x_t\right)}_{\text{up}}
$$

for token `t`, its k routed experts `e` with routing weights `g_te`, and the I intermediate neurons `j` of each expert.

Neuron `j` of expert `e` is a complete chain: two dot products with the token's hidden vector, the activation, and one column of the down projection scaled by the result. No chain reads another chain's result. Only the addition into `y_t` joins them, and the top-k combine performs that addition anyway.

So one kernel is enough. In GEMM terms the layer is one product, the down projection, whose reduction axis is the neurons and whose every step computes its own left operand on the way. That is the setting of [Stream-K](https://arxiv.org/abs/2301.03598): equal shares of a reduction axis, and a fix-up for the tiles two workgroups share, which here is the sum the layer needs anyway. The design forbids one cut, across a chain: if one workgroup computed gate and up and another down, the second would wait for the first. A third of a tile is a third of its neurons, with all three products.

## Tiles, units and one line of work

Sort the token rows of a call by expert and cut each expert's rows into blocks: a [tile](glossary.md#the-kernels-objects) is one expert and one block of its rows. The tile height is the smallest power of two that is at least `2 M k / max(E, 256)`, between 16 and 128 rows: for DeepSeek-V3's shape, 16 rows up to 256 tokens, 32 up to 512, 64 up to 1,024 and 128 above. Only the 16-row blocks of a tile that hold real rows are computed, so a 64-row tile costs by its 1 to 4 real row blocks.

A [unit](glossary.md#the-kernels-objects) is 64 neurons of one tile, with gate, up and down; an intermediate width of 2,048 gives 32 units per tile. Laid end to end in tile order, the units of all tiles form the work line: unit `u` is slice `u % 32` of tile `u // 32`.

A workgroup owns one contiguous range of the work line, and its place in that order is its rank. The units of one tile inside one range are a [piece](glossary.md#the-kernels-objects). Each piece stores its result, the tile's rows by H columns in fp32, to a [slab](glossary.md#the-kernels-objects) that no other piece writes, and the [reducers](glossary.md#the-kernels-objects) (workgroups at the end of their own work) add the slabs into y. Figure 2.1 points at all five on the plan of the next section.

<p align="center">
  <img src="fig/words.png" width="720" alt="A work line of 256 units in eight tiles, cut into six ranges, with one tile, one unit, one piece, one slab and one reducer labeled.">
  <br>
  <sub><b>Figure 2.1.</b> Tile, unit, piece, slab and reducer on one plan: one token, its eight experts, six workgroups. Drawn by <a href="anim/words.py"><code>docs/anim/words.py</code></a>.</sub>
</p>

## The cut is one integer division

Take the smallest call there is, one token and its eight experts: 8 tiles of one row, 32 units each, a work line of 256 units. For six workgroups, workgroup `w` owns the units from `cut[w]` to `cut[w + 1]`, with `cut[w] = w * 256 // 6`:

```python
>>> from zmoe.plan import plan
>>> p = plan([1] * 8, M=1, K=8, g=6)     # rows per expert, tokens, experts per token, grid
>>> p.cut, p.seams, p.slabs
((0, 42, 85, 128, 170, 213, 256), 4, 12)
>>> p.pieces(2)                          # (tile, first unit, end unit)
[(2, 21, 32), (3, 0, 32)]
>>> divmod(100, 32)                      # unit 100 is slice 4 of tile 3
(3, 4)
```

Every workgroup gets 42 or 43 units and evaluates the division for itself from its own index. Nothing is searched or looked up, and no workgroup asks another what is left. The kernel's form is `unit_range` in [zmoe/kernel/zmoe.py](../zmoe/kernel/zmoe.py).

The index `w` is the workgroup's rank, which it computes from its launch id. On this device family launch ids go to the XCDs round-robin, launch id `i` on XCD `i % 8`, and with r workgroups at work the rank of launch id `i` is `x * (r // 8) + min(x, r % 8) + i // 8` for `x = i % 8` (`xcd_rank`). Consecutive ranks, which are neighbors on the work line, then sit on one XCD: at r = 256, launch ids 0, 8, 16 and so on are ranks 0 to 31 on XCD 0. With six workgroups rank and launch id are equal.

<p align="center">
  <img src="fig/cut.gif" width="720" alt="Eight tiles of 32 units slide into one line of 256 units, five cut marks split the line into six equal shares, and unit 100 is traced back to tile 3 with a divmod.">
  <br>
  <sub><b>Figure 2.2.</b> A workgroup needs its own index and nothing else: one integer division gives its range of the line, and a divmod turns unit 100 back into slice 4 of tile 3. Drawn by <a href="anim/cut.py"><code>docs/anim/cut.py</code></a>.</sub>
</p>

Four of the five inner cuts fall inside a tile (the one at 128 is a tile boundary), and a cut inside a tile is a [seam](glossary.md#the-schedule). Tiles 1, 2, 5 and 6 have two writers each, so the plan has 12 pieces and 12 slabs. These are the planner's numbers: we did not run this call at a grid of 6 on the device.

## The grid size is a number you pass

The same division cuts the same line for any number of workgroups g.

| g | units per workgroup | seams | slabs |
|---|---|---|---|
| 6 | 42 or 43 | 4 | 12 |
| 8 | 32, a whole tile | 0 | 8 |
| 12 | 21 or 22 | 8 | 16 |
| 256 | 1 | 248 | 256 |

At g = 8 the cuts land on the tile boundaries: whole tiles, the tile-centric plan as one case of the formula. Every g gives a correct y (the largest we ran is 35,840; [examples/03_grid_size.py](../examples/03_grid_size.py) runs eight), and since another grid is another order of additions, the last bits of y can differ between grids.

<p align="center">
  <img src="fig/grid.gif" width="720" alt="The same line of 256 units is cut for 6, 8, 12 and 256 workgroups by one formula; at 8 the cuts fall on the tile boundaries and there is no seam.">
  <br>
  <sub><b>Figure 2.3.</b> One formula cuts the line for any grid, and every seam adds a slab: 4 seams at g = 6, none at 8, 248 at 256. Drawn by <a href="anim/grid.py"><code>docs/anim/grid.py</code></a>.</sub>
</p>

A seam has a price: one more piece, with its own slab (a full-width partial output, stored once and loaded once by a reducer), its own down passes and a restart of gate and up. The baseline pays nothing like it for a finer grid (chapter 1), and until we measured it on day 7 we believed that at the baseline's grid sizes Z-MoE would become the baseline. Every grid above the kernel's own grid, the one it takes by the grid rule below when none is passed, is slower. On system B, 512 workgroups take 1.02 to 1.22 of the time at the kernel's own grid over eight workload points. Even a grid of one workgroup per tile, which has no seam, takes 1.07 of that time at 64-token decode and 1.84 at 16 tokens. [Chapter 7](07-what-did-not-work.md) has the sweep up to the baseline's grids, and [results/grid_sweep.csv](../results/grid_sweep.csv) its data.

## Unequal tiles: a cost line, and cuts that snap to tile boundaries

With real routing the tiles differ, and the planner needs a price for each. Its cost model is `model` in [zmoe/kernel/cut.py](../zmoe/kernel/cut.py): a piece of a tile with n real 16-row blocks costs a fixed part F(n) = 10 + 30 n µs, for its slab stores and the restarts of its passes, plus v(n) = 28 + 0.5 n² µs per unit. This v is that of the builds of up to 64 rows (the 128-row build has its own), and the coefficients are fits (the section on the grid rule says to what). A whole tile of 32 units is then 952 µs with one real row block and 1,282 µs with four (computed): 1.35 times the cost for four times the rows, because a tile's weights are streamed once whatever its rows.

The planner counts in cost blocks. A tile with one real row block is 32 of them, and `cost_blocks` rounds every other tile to the nearest whole block on that scale. Six 64-row tiles with 4, 1, 1, 2, 1 and 3 real row blocks then cost 43, 32, 32, 35, 32 and 38 cost blocks, 212 in all. On a cost line they start at 0, 43, 75, 107, 142 and 174, and the ideal cuts for four workgroups are at `w * 212 / 4`: 53, 106 and 159.

Each ideal cut is then moved on its own. Where a tile boundary is nearer than the snap distance, the cut goes to the boundary and no seam is made; otherwise it stays inside the tile, at unit `d * 32 // c` for a cut `d` cost blocks into a tile of cost `c`. The snap distance is 1.5 F(n), one and a half times the fixed cost of a piece of the tile the ideal cut falls in, and at most a third of a share (`snap_k`, `snap_dist`). In the tiles with one real row block, where these three cuts fall, that is 2.0 cost blocks. Cut 1 lies 10 blocks into tile 1 and becomes its unit 10. Cut 2 lies 1.0 block before the end of tile 2 and snaps to that boundary. Cut 3 lies 17 blocks into tile 4. In units the cut is 0, 42, 96, 145, 192, and the shares cost 53, 54, 52 and 53 blocks.

<p align="center">
  <img src="fig/cost-line.png" width="720" alt="The six tiles of 43, 32, 32, 35, 32 and 38 cost blocks laid end to end on a cost line, with the ideal cuts at 53, 106 and 159 as thin lines, the cuts taken as marks and the snap distance as a bracket at every tile boundary; a second strip shows the line from 96 to 117 ten times wider, where the ideal cut at 106 is taken at 107, the end of tile 2.">
  <br>
  <sub><b>Figure 2.4.</b> The six tiles of this section: a cut is taken where the ideal cut falls (53 and 159), unless a tile boundary is nearer than a seam is worth; then it snaps to the boundary (106 moves to 107). The bracket at a tile boundary is the snap distance: 2.0 cost blocks on the side of a tile with one real row block, 3.5 in tile 3, which has two. Drawn by <a href="anim/cost_line.py"><code>docs/anim/cost_line.py</code></a>.</sub>
</p>

On the device this is a prefix sum over the tiles' costs and a scatter: each tile works out which workgroups have their ideal cut inside it and writes their `cut[w]`, so nothing is searched here either. Tiles of one cost are not snapped, which gives the equal-unit cut again. The rule and its host mirror, `cut_table`, are in [zmoe/kernel/cut.py](../zmoe/kernel/cut.py).

## The grid rule leaves workgroups without work where seams cost more

Called without a grid, the kernel launches 256 workgroups, one per compute unit, and a rule decides how many of them work. The rule weighs the workgroups it would leave without work against the tile crossings of an equal-unit cut on all 256. For n tiles it takes s, the largest of 1, 2, 3, 4, 8, 16 and 32 that is at most `256 // n`, and tests

```
n * (256 - n * s) * 338  <  SEAM * (662 * 256 + 338 * n * s)
```

Where the test holds the call is aligned: every tile is cut into s equal slices, one workgroup each, and the other 256 - n s workgroups own nothing. Rank `w` owns slice `w % s` of tile `w // s`, which is that tile's units from `(w % s) * 32 // s` to `(w % s + 1) * 32 // s`; at s = 3 the slices end at units 10, 21 and 32. The left side prices the workgroups without work. The right side prices the tile crossings, and SEAM = 24 is one crossing in units of the time a tile takes to stream. None of these constants is derived: 338, 662, SEAM and the five coefficients of the cost model are all fits to measurements of the first system. Up to 256 tiles the test fails in one band, 129 to 153 (computed).

Above 256 tokens the tiles must also be of near-equal cost, the costliest at most 1.4 times the mean; otherwise the call is cut by work. This can fail only with 128-row tiles (above 1,024 tokens), which cost 32 to 99 cost blocks; up to 64 rows the costliest tile is 43 against a mean of at least 32. An example, computed with the planner: 2,048 tokens that give half of the 256 experts 112 rows and the other half 16 make tiles of 87 and 32 cost blocks, the costliest 1.46 times the mean, and the call is cut by work.

## What real calls look like

A key names a workload point by its tokens and routing: m16dec is 16 tokens of recorded decode routing, and m576real is 576 tokens of recorded prefill routing. The key showcase is 4,096 tokens with balanced routing, in which every expert gets exactly 128 rows: synthetic, and the best case for an equal cut.

| call | tiles | plan and cut | shares |
|---|---|---|---|
| m1dec | 8 | aligned, 32 slices per tile | 256 workgroups, 1 unit each |
| m2dec | 15 or 16 | aligned, 16 slices per tile | 2 units each; with 15 tiles 16 workgroups own nothing |
| m16dec | 75 to 82 | aligned, 3 slices per tile | 10 + 11 + 11 units; 10 to 31 workgroups own nothing |
| m64dec | 146 to 148 | not aligned: equal-unit cut on 256 | 18 or 19 units; 1.54 pieces per workgroup |
| m256dec | 246 to 252 | aligned, one tile per workgroup | 32 units each |
| m576real | 189 to 241, of 64 rows | aligned, one tile per workgroup | 15 to 67 workgroups own nothing; tiles have 1 to 4 real row blocks |
| m1536real | 230 to 259, of 128 rows, unequal | cut by work on all 256 | |
| showcase | 256 equal tiles of 128 rows | aligned, one tile per workgroup | 32 units each |

The ranges are over the routing draws whose plans we recorded: three at 16, 64 and 256 tokens, eight at the other points. Other draws give other counts: over 16 more draws a 64-token call has 133 to 154 tiles, and the grid rule aligns the two with 154 (computed). Figure 2.5 draws one draw each of m16dec and m64dec ([results/plans_decode.json](../results/plans_decode.json)), the two decode points we lose (1.05 and 1.10 of the baseline's time). [Chapter 4](04-where-the-time-goes.md) splits both gaps in microseconds.

<p align="center">
  <img src="fig/real-plans.png" width="720" alt="Two plans drawn as rows of 32 units per tile: a 16-token decode call with 75 tiles, each cut into three slices, and a 64-token decode call with 146 tiles, set in two columns, cut into 256 shares that cross tile boundaries.">
  <br>
  <sub><b>Figure 2.5.</b> Why the two decode points are uneven. At 16 tokens (75 tiles) every tile is cut 10 + 11 + 11, so its three workgroups do not end together. At 64 tokens (146 tiles) the 256 shares of 18 or 19 units ignore the tile boundaries, and more than half of the workgroups own pieces of two tiles. Drawn by <a href="anim/real_plans.py"><code>docs/anim/real_plans.py</code></a>.</sub>
</p>

## How a call learns its tiles

A call arrives with its top-k ids and no tiles. Up to 256 tokens the compute kernel plans by itself: there is neither a sorter nor a plan launch, so the call is one launch, and every workgroup rebuilds the plan from the ids before it works. The plan is arithmetic over the 256 threads of a workgroup (compare, count, prefix sum through local memory), and it has two forms. In the route plan, up to 16 tokens, a thread stands for one route (a token and one of its k experts). In two scans over the routes it counts the routes of its expert in front of its own, which gives its row, and the experts with a smaller id that have a route, which gives its tile. In the token plan, up to 256 tokens, thread t builds a mask of 256 expert bits for token t; thread e counts the tokens that name expert e and takes a prefix sum over the tiles of the experts in front of it. Both forms give the sorter's order, tiles in expert order and an expert's rows in token order. Every workgroup does this arithmetic on the same ids in its own local memory, so all 256 arrive at the same plan and exchange nothing.

In a stamped build on system B, the plan costs each workgroup 3.2 µs at 1 token, 8.5 µs at 13 to 16 tokens, 3.8 µs at 64 and 5.2 µs at 256. The two forms are why 16 tokens cost more than 64.

Above 256 tokens a plan kernel runs first. It sorts the rows by expert and writes the tiles and the cut, then the compute kernel is launched: two launches, so "one kernel in one launch" holds there for the compute kernel only.

## At most g - 1 tiles are split

A line cut into g ranges has g - 1 inner cuts, and a cut lies inside one tile at most. So at most g - 1 tiles have a second writer, whatever the number of tokens. The bound is Stream-K's, and here it bounds the fix-up in bytes too: a call writes one slab per tile and one more per seam, so at most g - 1 more.

## Read next

- [3. The kernel](03-the-kernel.md): what a workgroup does with its pieces, and how the slabs become y without an atomic.
- [7. What did not work](07-what-did-not-work.md): the grid sweep, and the finer cost models we tried for the cut.

---
<p align="right"><a href="01-the-problem.md">&larr; previous</a> &nbsp;|&nbsp; <a href="README.md">Contents</a> &nbsp;|&nbsp; <a href="03-the-kernel.md">next &rarr;</a></p>
