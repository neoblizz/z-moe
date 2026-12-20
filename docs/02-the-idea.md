[Z-MoE](../README.md) / [Documentation](README.md) / 2. The Idea

# 2. The Idea

This chapter describes how Z-MoE divides the work of a call among the workgroups. A workgroup finds the units it owns with one integer division on its own index, for any grid size, and when the work is cut for g workgroups, at most g - 1 tiles are split. However, every cut inside a tile adds a partial output. A finer grid therefore has a cost, and every grid above the kernel's own grid is slower. The arithmetic is in [zmoe/plan.py](../zmoe/plan.py) and [zmoe/kernel/cut.py](../zmoe/kernel/cut.py), which do not need a GPU. Once the package is installed (`pip install -e .`), [examples/04_read_a_plan.py](../examples/04_read_a_plan.py) prints the two plans that this chapter works through.

Systems A and B, the first system, held timing and a stamped build are defined in [1. The Problem](01-the-problem.md#terms-and-conventions).

## The Layer as a Sum

Written one neuron at a time, a call of the layer computes

$$
y_t = \sum_{e \in \mathrm{top}_k(t)} g_{te} \sum_{j=1}^{I} \underbrace{W^{\mathrm{down}}_{e}[:, j]}_{\text{down}} \cdot \underbrace{\mathrm{silu}\left(w^{\mathrm{gate}}_{e,j} \cdot x_t\right)}_{\text{gate}} \cdot \underbrace{\left(w^{\mathrm{up}}_{e,j} \cdot x_t\right)}_{\text{up}}
$$

for token `t`, where `e` runs over the k experts that the token is routed to, `g_te` is the routing weight of the token for that expert, and `j` runs over the I intermediate neurons of the expert.

Neuron `j` of expert `e` is a complete chain of computation, which consists of two dot products with the hidden vector of the token, the activation, and one column of the down projection scaled by the result. No chain reads the result of another chain. The only operation that joins the chains is the addition into `y_t`, and the top-k combine has to perform that addition in any case.

One kernel is therefore enough to compute the layer. In GEMM terms the layer is a single product, the down projection, whose reduction axis is the neurons, and every step along that axis computes its own left operand on the way. This is the setting of [Stream-K](https://arxiv.org/abs/2301.03598), in which a reduction axis is cut into equal shares and a fix-up step handles the tiles that two workgroups share. In our case the fix-up is the sum that the layer needs anyway. The only cut that the design does not allow is a cut across a chain, because if one workgroup computed gate and up and another computed down, the second would have to wait for the first. A workgroup that owns a third of a tile thus computes all three products for a third of the tile's neurons.

## Tiles and Units

The token rows of a call are sorted by expert, and the rows of each expert are cut into blocks. A [tile](glossary.md#kernel-objects) is one expert together with one block of its rows. The tile height is the smallest power of two that is at least `2 M k / max(E, 256)`, and it is limited to the range of 16 to 128 rows. For DeepSeek-V3's shape the tiles have 16 rows up to 256 tokens and 32 rows up to 512 tokens. Larger calls of this shape have tiles of 64 rows up to 1,024 tokens and of 128 rows above that. Only the 16-row blocks of a tile that hold real rows are computed, so the cost of a 64-row tile depends on how many of its row blocks are real, from 1 to 4.

A [unit](glossary.md#kernel-objects) is 64 neurons of one tile, with gate, up and down for each of them. With an intermediate width of 2,048 a tile has 32 units. Laid end to end in tile order, the units of all tiles form the work line, on which unit `u` is slice `u % 32` of tile `u // 32`.

A workgroup owns one contiguous range of the work line, and we call the position of its range on the line its rank. The units of one tile that lie inside one range form a [piece](glossary.md#kernel-objects). Each piece stores its result, the rows of its tile by H columns in fp32, to a [slab](glossary.md#kernel-objects) that no other piece writes. The [reducers](glossary.md#kernel-objects), which are workgroups that have reached the end of their own work, add the slabs into y. Figure 2.1 shows a tile, a unit, a piece, a slab and a reducer on the plan that the next section works through.

<p align="center">
  <img src="fig/words.png" width="720" alt="A work line of 256 units in eight tiles is cut into six ranges, one for each workgroup. Below the line are a row of slabs and the output y, which is divided among the reducers. One tile, one unit, one piece, one slab and one reducer are marked, and each of the five words is printed with its definition.">
  <br>
  <sub><b>Figure 2.1.</b> A tile, a unit, a piece, a slab and a reducer in the plan of a call with one token and its eight experts on six workgroups. Drawn by <a href="anim/words.py"><code>docs/anim/words.py</code></a>.</sub>
</p>

## Cutting the Work

Consider the smallest possible call, which has one token and its eight experts. It has 8 tiles of one row with 32 units each, so its work line is 256 units long. With six workgroups, workgroup `w` owns the units from `cut[w]` to `cut[w + 1]`, where `cut[w] = w * 256 // 6`:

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

Every workgroup receives 42 or 43 units, and it evaluates the division itself from its own index. A workgroup therefore does not search or look anything up, and it does not have to ask another workgroup what work is left. The kernel's version of this division is the function `unit_range` in [zmoe/kernel/config.py](../zmoe/kernel/config.py).

The index `w` is the rank of the workgroup, which it computes from its launch id. On this device family launch ids go to the XCDs round-robin, so launch id `i` runs on XCD `i % 8`. When r workgroups have work, the rank of launch id `i` is `x * (r // 8) + min(x, r % 8) + i // 8` with `x = i % 8`, and the function `xcd_rank` computes it. Consecutive ranks, which are neighbors on the work line, are then on the same XCD. At r = 256, for example, the launch ids 0, 8, 16 and so on are the ranks 0 to 31 on XCD 0. With six workgroups the rank is equal to the launch id.

<p align="center">
  <img src="fig/cut.gif" width="720" alt="Animation in which eight tiles of 32 units are joined into one line of 256 units, five cut marks divide the line into six equal shares, and unit 100 is traced back to tile 3 with a divmod. The number under each cut mark is the first unit of a workgroup.">
  <br>
  <sub><b>Figure 2.2.</b> The work line of the call with one token and its eight experts, cut for six workgroups. One integer division on the index of a workgroup gives its range of the line, and a divmod maps unit 100 back to slice 4 of tile 3. Drawn by <a href="anim/cut.py"><code>docs/anim/cut.py</code></a>.</sub>
</p>

Four of the five inner cuts fall inside a tile, and the remaining one, at unit 128, is on a tile boundary. We call a cut inside a tile a [seam](glossary.md#schedule). Tiles 1, 2, 5 and 6 have two writers each, so the plan has 12 pieces and 12 slabs. These numbers were computed by the planner, and we did not run this call at a grid of 6 on the device.

## Grid Size

The same division cuts the work line for any number of workgroups g, and we call the resulting cut the equal-unit cut. The following table shows the cut of the one-token call for four grid sizes.

| g | Units per workgroup | Seams | Slabs |
|---|---|---|---|
| 6 | 42 or 43 | 4 | 12 |
| 8 | 32, a whole tile | 0 | 8 |
| 12 | 21 or 22 | 8 | 16 |
| 256 | 1 | 248 | 256 |

At g = 8 the cuts land on the tile boundaries and every workgroup receives a whole tile, so the tile-centric plan is a special case of the formula. Every g gives a correct y, although the last bits of y can differ between grids, because a different grid performs the additions in a different order. The largest grid we ran is 35,840, and [examples/03_grid_size.py](../examples/03_grid_size.py) runs eight grids.

<p align="center">
  <img src="fig/grid.gif" width="720" alt="Animation in which the same line of 256 units is cut for 6, 8, 12 and 256 workgroups by one formula. A square marks every seam, which is a cut that falls inside a tile. At 8 workgroups the cuts fall on the tile boundaries and there is no seam.">
  <br>
  <sub><b>Figure 2.3.</b> The work line of the call with one token and its eight experts, cut by one formula for four grid sizes. Every seam adds a slab, and the cut has 4 seams at g = 6, none at 8 and 248 at 256. Drawn by <a href="anim/grid.py"><code>docs/anim/grid.py</code></a>.</sub>
</p>

A seam costs one more piece, which has its own slab (a full-width partial output that is stored once and loaded once by a reducer), its own down passes and a restart of gate and up. The baseline pays nothing comparable for a finer grid, as chapter 1 describes. Until we measured finer grids on day 7, we believed that Z-MoE would take the baseline's time at the baseline's grid sizes. The measurement showed that every grid above the kernel's own grid is slower, where the kernel's own grid is the one that the kernel takes when none is passed, according to the grid rule described below. On system B, a grid of 512 workgroups takes 1.02 to 1.22 of the time at the kernel's own grid over eight workload points. Even a grid of one workgroup per tile, which has no seam, takes 1.07 of that time at 64-token decode and 1.84 at 16 tokens. The sweep up to the baseline's grids is in [7. What Did Not Work](07-what-did-not-work.md), and its data is in [results/grid_sweep.csv](../results/grid_sweep.csv).

## Unequal Tiles

With real routing the tiles differ, so the planner needs a cost for each of them. Its cost model is the function `model` in [zmoe/kernel/cut.py](../zmoe/kernel/cut.py). In this model a piece of a tile with n real 16-row blocks has a fixed cost of F(n) = 10 + 30 n µs for its slab stores and the restarts of its passes. In addition, each of its units costs v(n) = 28 + 0.5 n² µs. This v applies to the builds of up to 64 rows, and the 128-row build has a v of its own. The coefficients were fitted, and the section on the grid rule says to which measurements. According to the model, a whole tile of 32 units costs 952 µs with one real row block and 1,282 µs with four. Four times the rows thus cost 1.35 times as much, because the weights of a tile are streamed once regardless of how many rows it has.

The planner counts cost in cost blocks. A tile with one real row block is 32 cost blocks, and `cost_blocks` rounds every other tile to the nearest whole block on that scale. As an example, consider six 64-row tiles laid end to end on a cost line. The following table gives the number of real row blocks, the cost and the start of each tile on that line.

| Tile | Real row blocks | Cost blocks | Start on the cost line |
|---|---|---|---|
| 0 | 4 | 43 | 0 |
| 1 | 1 | 32 | 43 |
| 2 | 1 | 32 | 75 |
| 3 | 2 | 35 | 107 |
| 4 | 1 | 32 | 142 |
| 5 | 3 | 38 | 174 |

The six tiles cost 212 cost blocks in total. The ideal cuts for four workgroups are at `w * 212 / 4`, which gives 53, 106 and 159.

Each ideal cut is then adjusted independently of the others. If a tile boundary is nearer to it than the snap distance, the cut moves to the boundary and no seam is created. Otherwise the cut stays inside the tile, at unit `d * 32 // c` when it lies `d` cost blocks into a tile of cost `c`. The snap distance is 1.5 F(n), that is, one and a half times the fixed cost of a piece of the tile in which the ideal cut falls, but at most a third of a share. The functions `snap_k` and `snap_dist` compute it. The three cuts of the example fall in tiles with one real row block, where the snap distance is 2.0 cost blocks. Cut 1 lies 10 blocks into tile 1 and becomes unit 10 of that tile. Cut 2 lies 1.0 block before the end of tile 2, so it snaps to that boundary. Cut 3 lies 17 blocks into tile 4 and stays inside it. In units the resulting cut is 0, 42, 96, 145, 192. The four shares then cost 53, 54, 52 and 53 blocks.

<p align="center">
  <img src="fig/cost-line.png" width="720" alt="Six tiles of 43, 32, 32, 35, 32 and 38 cost blocks are laid end to end on a cost line. Thin lines show the ideal cuts at 53, 106 and 159, thick marks show the cuts that are taken, and a bracket at every tile boundary shows the snap distance. A second strip shows the line from 96 to 117 at ten times the scale, where the ideal cut at 106 is taken at 107, which is the end of tile 2. A key under the strips names the three kinds of mark.">
  <br>
  <sub><b>Figure 2.4.</b> The cost line of the six tiles of this section, with the ideal cuts for four workgroups and the cuts that are taken. The bracket at a tile boundary shows the snap distance, which is 2.0 cost blocks on the side of a tile with one real row block and 3.5 in tile 3, which has two. A cut is taken where the ideal cut falls (53 and 159) unless a tile boundary is nearer than the snap distance, in which case it snaps to the boundary (106 moves to 107). Drawn by <a href="anim/cost_line.py"><code>docs/anim/cost_line.py</code></a>.</sub>
</p>

On the device this cut, which we call the cut by work, is computed with a prefix sum over the costs of the tiles and a scatter. Each tile works out which workgroups have their ideal cut inside it and writes their `cut[w]`, so this step does not need a search either. When all tiles have the same cost, no cut is snapped, and the result is again the equal-unit cut of the previous sections. The rule and its host mirror, `cut_table`, are in [zmoe/kernel/cut.py](../zmoe/kernel/cut.py).

## The Grid Rule

When the kernel is called without a grid, it launches 256 workgroups, one per compute unit, and a rule decides how many of them work. The rule weighs the workgroups that it would leave without work against the tile crossings of an equal-unit cut on all 256. For n tiles it takes s as the largest of 1, 2, 3, 4, 8, 16 and 32 that is at most `256 // n`, and it tests the inequality

```
n * (256 - n * s) * 338  <  SEAM * (662 * 256 + 338 * n * s)
```

We say that a call is aligned when the test holds. In an aligned call every tile is cut into s equal slices with one workgroup per slice, and the other 256 - n s workgroups own nothing. Rank `w` owns slice `w % s` of tile `w // s`, that is, the units of that tile from `(w % s) * 32 // s` to `(w % s + 1) * 32 // s`. At s = 3 the slices end at units 10, 21 and 32. The left side of the test is the cost of the workgroups without work, and the right side is the cost of the tile crossings. The constant SEAM = 24 is the cost of one crossing, expressed as a multiple of the time that a tile takes to stream. The numbers 338 and 662, SEAM and the five coefficients of the cost model are not derived. They were all fitted to measurements of the first system. We computed that, up to 256 tiles, the test fails in one band, from 129 to 153 tiles.

Above 256 tokens a call is aligned only if its tiles are also of near-equal cost, which means that the costliest tile costs at most 1.4 times the mean. Otherwise the call is cut by work. This condition can fail only with 128-row tiles, which are used above 1,024 tokens and cost 32 to 99 cost blocks. With tiles of up to 64 rows it cannot fail, because the costliest tile costs 43 cost blocks against a mean of at least 32. As an example, we used the planner to compute the plan of a call of 2,048 tokens in which half of the 256 experts receive 112 rows and the other half 16. Its tiles cost 87 and 32 cost blocks, so the costliest is 1.46 times the mean, and the call is cut by work.

## Plans of Real Calls

We name a workload point by a key that gives its number of tokens and its routing. For example, m16dec is 16 tokens of recorded decode routing, and m576real is 576 tokens of recorded prefill routing. The key named showcase stands for 4,096 tokens with balanced routing, in which every expert receives exactly 128 rows. The following table lists the plans at eight workload points.

| Call | Tiles | Plan and cut | Shares |
|---|---|---|---|
| m1dec | 8 | aligned, 32 slices per tile | 256 workgroups, 1 unit each |
| m2dec | 15 or 16 | aligned, 16 slices per tile | 2 units each; with 15 tiles 16 workgroups own nothing |
| m16dec | 75 to 82 | aligned, 3 slices per tile | 10 + 11 + 11 units; 10 to 31 workgroups own nothing |
| m64dec | 146 to 148 | not aligned: equal-unit cut on 256 | 18 or 19 units; 1.54 pieces per workgroup |
| m256dec | 246 to 252 | aligned, one tile per workgroup | 32 units each |
| m576real | 189 to 241, of 64 rows | aligned, one tile per workgroup | 15 to 67 workgroups own nothing; tiles have 1 to 4 real row blocks |
| m1536real | 230 to 259, of 128 rows, unequal | cut by work on all 256 | |
| showcase | 256 equal tiles of 128 rows | aligned, one tile per workgroup | 32 units each |

The ranges in the table are over the routing draws whose plans we recorded. There are three such draws each at 16, 64 and 256 tokens and eight at each of the other points. Other draws give different counts. For example, the plans that we computed for 16 more draws of a 64-token call have between 133 and 154 tiles, and the grid rule aligns the two draws with 154 tiles. Figure 2.5 shows the plans of one draw each of m16dec and m64dec ([results/plans_decode.json](../results/plans_decode.json)). These are the two decode points at which Z-MoE is slower than the baseline, with 1.05 and 1.10 of the baseline's time, and [4. Where the Time Goes](04-where-the-time-goes.md) breaks both gaps down in microseconds.

<p align="center">
  <img src="fig/real-plans.png" width="720" alt="Two plans are drawn with one row of 32 units per tile, and two shades of blue alternate from one workgroup to the next. The first is a 16-token decode call with 75 tiles, each cut into three slices. The second is a 64-token decode call with 146 tiles, set in two columns and cut into 256 shares that cross tile boundaries.">
  <br>
  <sub><b>Figure 2.5.</b> The plans of one draw each of m16dec (75 tiles, each cut into 10 + 11 + 11 units) and m64dec (146 tiles, cut into 256 shares of 18 or 19 units). The work at these two decode points is uneven because at 16 tokens the three workgroups of a tile receive unequal slices and do not finish together, and at 64 tokens the shares do not follow the tile boundaries, so that more than half of the workgroups own pieces of two tiles. Drawn by <a href="anim/real_plans.py"><code>docs/anim/real_plans.py</code></a>.</sub>
</p>

## Building the Tiles

A call arrives with its top-k ids but without tiles. Up to 256 tokens the compute kernel plans by itself. There is neither a sorter nor a plan launch, so the call is one launch, and every workgroup rebuilds the plan from the ids before it starts to work. The plan is arithmetic over the 256 threads of a workgroup (compare, count, prefix sum through local memory), and it has two forms.

In the route plan, used up to 16 tokens, a thread stands for one route (a token and one of its k experts). In two scans over the routes the thread counts the routes of its expert in front of its own, which gives its row, and the experts with a smaller id that have a route, which gives its tile. In the token plan, used up to 256 tokens, thread t builds a mask of 256 expert bits for token t. Thread e then counts the tokens that name expert e and takes a prefix sum over the tiles of the experts in front of it. Both forms give the same order as the sorter, with the tiles in expert order and the rows of an expert in token order. Every workgroup does this arithmetic on the same ids in its own local memory, so all 256 workgroups arrive at the same plan without exchanging anything.

In a stamped build on system B, the plan costs each workgroup 3.2 µs at 1 token and 8.5 µs at 13 to 16 tokens. In the same build it costs 3.8 µs at 64 tokens and 5.2 µs at 256 tokens. The plan costs more at 16 tokens than at 64 because the two calls use different forms of it.

Above 256 tokens a plan kernel runs first. It sorts the rows by expert and writes the tiles and the cut, and then the compute kernel is launched. Such a call is two launches, so "one kernel in one launch" holds there for the compute kernel only.

## Number of Split Tiles

A line that is cut into g ranges has g - 1 inner cuts, and a cut lies inside at most one tile. Therefore at most g - 1 tiles have a second writer, whatever the number of tokens. This is the bound of Stream-K. Here it also bounds the fix-up in bytes, because a call writes one slab per tile and one more per seam, so the seams add at most g - 1 slabs.

## See Also

- [3. The Kernel](03-the-kernel.md) describes what a workgroup does with its pieces and how the slabs are summed into y without atomics.
- [7. What Did Not Work](07-what-did-not-work.md) has the grid sweep and the finer cost models that we tried for the cut.

---
<p align="right"><a href="01-the-problem.md">&larr; previous</a> &nbsp;|&nbsp; <a href="README.md">Contents</a> &nbsp;|&nbsp; <a href="03-the-kernel.md">next &rarr;</a></p>
