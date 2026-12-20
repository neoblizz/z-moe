[Z-MoE](../README.md) / [Documentation](README.md) / 7. What Did Not Work

# 7. What Did Not Work

This chapter describes the ideas that we dropped. Four of them were attempts to put idle workgroups to use. An idle workgroup, however, does not translate one for one into lost capacity, because the workgroups share one memory stream. We group the other ideas by the reason they failed, and for each one we give the bound that made it look right and the measurement that stopped it. The published kernel does not contain the code of most of these ideas. Some of it never entered the kernel, and the rest we removed from the source after the measurements, with its switches. Where an idea can still be selected in this tree, its section names the argument or the field, and the fields are those of `ZMoeConfig` in [zmoe/kernel/config.py](../zmoe/kernel/config.py).

The results hold for this kernel on the AMD Instinct MI355X, at the layer shape of DeepSeek-V3 with 4-bit weights. A ratio in this chapter is the time of the call with the idea divided by the time of the call without it, so a ratio below 1 means that the call with the idea is faster. Both calls are measured with held timing, which is described in [6. Experiments](06-experiments.md). A number is measured unless we say that it is computed. A computed number comes from a replay of stored timestamps or from a model, which makes it a bound. Systems A and B and the first system are defined in [1. The Problem](01-the-problem.md#terms-and-conventions). On the first system the two variants of a comparison were called in one process on one GPU.

## Load Balancing

The four ideas in this group all ran into the fact that a [pass](glossary.md#kernel-objects) costs more when every workgroup is at work than it does in the [tail](glossary.md#schedule). The costs in microseconds are given in [4. Where the Time Goes](04-where-the-time-goes.md). Three of the four ideas were stopped by a replay, and we never built them.

### Helping Late Workgroups

At decode the last workgroup ends its work 4 to 9 % of the call's time later than the mean. The idea was to let a workgroup that has finished run the remaining down passes of a late workgroup on the same [XCD](glossary.md#layer-and-device). We computed two ratios from the timestamps of systems A and B. Perfect help gives 0.945 to 0.972, counted in compute-unit time, whereas a replay gives 0.994 to 0.998. The in-kernel timestamps of system B show that a down pass costs 1.5 to 1.7 times as much with every workgroup at work as it does in the empty tail, so the helpers take back what the late workgroups gain. In the replay the idea pays off at one point only, 576 tokens of real prefill routing, where the ratio is 0.946.

### Splitting the Heaviest Tiles

At 576 tokens of real routing, 15 to 67 of the 256 workgroups own nothing, while the [tiles](glossary.md#kernel-objects) with four real row blocks end last. The idea was to give each of the heaviest tiles two workgroups. This would save 8.7 % if a pass cost the same at any load, but the replay of the timestamps of system B gives a ratio of 0.995. Both of these numbers are computed. In the launches of both systems at 512 to 768 tokens, every whole tile runs 1.13 to 1.23 times as long when all 256 workgroups are at work, so the tiles of the next heaviest class become the last to end.

### A 32-Neuron Unit

At 16-token decode a tile of 32 [units](glossary.md#kernel-objects) is cut into slices of 10, 11 and 11 units. The workgroups that own 11 units end last. We had estimated that a unit of half the size would gain 11 µs, which is 3.6 % of the call. The replay of the timestamps of system B gives a ratio of 0.9986 before any cost is charged and 0.9998 to 1.0046 afterwards, all three of which are computed. The reason is that a tile of 64 half-size units is cut into three slices of 21, 21 and 22, so the largest share is still 11 units. We also computed that no unit size gains more than 0.9 %.

### Pooled Reduction

Pooled reduction is the one idea of this group that we built. A [reducer](glossary.md#kernel-objects) that has nothing ready in its own share sums the chunks that are ready in the share of another reducer. From stored timestamps at 1,536 and 3,072 tokens of real routing, we computed a bound of 0.94 to 0.95 for the ratio. Five runs on both systems measured 0.984 to 0.995, with unchanged output bits. We also found that 162 to 228 of the 256 reducers were still busy with their own shares after the last workgroup had ended its work. We did not merge this code into the kernel.

## Grid Size

### The Baseline's Grids

In Stream-K, a grid with as many workgroups as there are tiles gives the data-parallel kernel. We therefore expected that Z-MoE at the baseline's own grids would take the baseline's time. Those grids are 2,560 to 35,840 workgroups, where we launch 256. Every grid computed a correct y in 624 checked calls. At the baseline's grids, however, the call took 1.61 to 5.14 times the baseline's time on system B, and we ran two of the points again on system A.

One example is the call of 4,096 tokens with balanced routing, in which every expert receives exactly 128 rows. With 35,840 workgroups this call took 13,996 µs on system B. The baseline took 2,724 µs, and the call at the kernel's own grid took 2,233 µs. Figure 7.1 shows the time at every grid, and no dot lies below the one at the kernel's own grid.

<p align="center">
  <img src="fig/grid-sweep.png" width="720" alt="Eight small panels, one for each workload point. Each panel plots the time of a call as a multiple of its time at the kernel's own grid of 256, on an axis that doubles from 1 to 8. The horizontal axis is the number of workgroups launched, from 256 to 35,840. Each panel has two blue marks at 256, one for the kernel's own grid and one for a grid forced to that number, and no blue mark lies below the one at the kernel's own grid. An orange line marks the baseline's time, and two orange stems mark its grids. A key under the panels names the three kinds of mark.">
  <br>
  <sub><b>Figure 7.1.</b> Time of a call relative to its time at the kernel's own grid, against the number of workgroups launched, at eight workload points (held timing, system B). Every grid above the kernel's own 256 is slower at every point, and at the baseline's grids the call takes 1.61 to 5.14 times the baseline's time. Drawn by <a href="anim/grid_sweep.py"><code>docs/anim/grid_sweep.py</code></a>.</sub>
</p>

A unit cuts the reduction dimension of the down projection, so every additional [piece](glossary.md#kernel-objects) of a tile is one more full-width fp32 [slab](glossary.md#kernel-objects) that has to be stored and summed. We computed that at 4,096 balanced tokens the slabs grow from 0.88 to 28.0 GiB per call. The workgroups of the baseline cut the outputs and add atomically, so its fine grid moves no extra data. To match it, Z-MoE would need atomics or units that cut the outputs, which would be another algorithm. In the code the grid is the `grid` argument of a call, and it is `g` in the kernel's own op `ZMoeOp` ([zmoe/kernel/op.py](../zmoe/kernel/op.py)).

## Cost Models for the Cut

The cut in the current kernel weights the tiles by their cost and snaps to tile boundaries, as described in [2. The Idea](02-the-idea.md). The first weighted cut, on day 2, did not snap. At 1,024 tokens of uniform routing on the first system it took 1,458.7 µs where the equal cut took 1,282.7 µs, because it split tiles that the equal cut leaves whole. Fits of the busy time per workgroup explained most of its variance, so we went on to two finer models.

### Per-XCD Weights

At 4,096 balanced tokens the busy time had a spread of 6.5 to 11.7 % across the workgroups on three GPUs of the first system. We tried a cut that weights the share of every workgroup by a factor for its XCD, which is taken from the busy times of the previous launch. The weighted cut brought the spread down to 4.1 to 5.6 %, but never to the 3 % that we wanted. The call itself became slower, at a ratio of 1.012 to 1.039. Every cut that the weights bend is a [seam](glossary.md#schedule). The code of this cut is not in the published kernel.

### Two-Resource Cost Line and Exact Cut

We fitted a cost line of max(matrix time, time to stream its bytes) to stored busy times, and the fit was worse than that of the model in use. At prefill we computed a residual that was 2.1 to 3.9 times as large.

A cut by exact charge, on the other hand, did improve the balance. Without it the maximum busy time was between 1.19 and 1.27 times the mean, and with it between 1.08 and 1.15. The call paid 46 to 58 µs more plan time for this. At 3,072 tokens of real routing, one of the two points that we had named in advance, the ratio was 0.960 to 0.972. At the other point, 1,536 tokens, the holds on both systems are [not counted](glossary.md#measurement), and we report no ratio. A second version, whose plan cost less time, gave 0.990 to 0.991 at 3,072 tokens. The residual of the model is 2 to 3 %, depending on the system and on the draw. The model also prices a seam too low, since with this second version the mean busy time rose by 1.2 to 6.7 % where the model had predicted a rise of 0.7 to 1.3 %. Neither the cost line nor the exact cut is in the published kernel.

## Number Formats

### Native 4-Bit Matrix Instructions

On the first system the scaled matrix instruction, which takes 4-bit weight codes as they are together with fp8 activations, runs at about twice the rate of the bf16 instruction that the kernel uses. A prototype with this instruction was correct for its quantization, but it was slower. At 1 token it took 107.9 µs against 90.1 µs. At 1,024 balanced tokens it took 1,185.6 µs against 1,093.2 µs. When we removed every matrix instruction, a 2,048-token balanced launch went from 1,388.7 to 1,272.2 µs. Arithmetic was therefore 8 % of the launch, which is the most that a faster instruction can gain. The output of the prototype also leaves 83 % of its elements outside our tolerance.

### Two fp8 Terms per Activation

If each bf16 activation is split into two fp8 terms, the native instruction can still be used and the tolerance is met, since host arithmetic finds 0 elements outside it. The scheme is no faster, however, because on system B the two scaled instructions, one per term, take as long as the four bf16 instructions that they replace. A gain would therefore need a native instruction that is more than twice as fast. This scheme never entered the kernel.

### Half-Precision Partial Outputs

A slab in f16 has half the bytes of a slab in fp32. In one run on system B the build with f16 slabs took 0.934 of the default's time at 4,096 balanced tokens, ahead of the [q15](glossary.md#kernel-objects) format at 0.950. However, the f16 build fails 100 of the 350 rows of the correctness matrix. Its elements outside the tolerance are not rounding ties, because each partial output is rounded to 11 significant bits and an output element sums at least 8 of them. The code of this format is not in the published kernel.

### q15 without Channel Exponents

The q15 format stores the 8 output channels of a slot in 16 bits each, with one exponent that they share. A slot is four adjacent columns in each of two neighboring 16-column blocks. The format passed the correctness matrix on synthetic weights. A probe with one scaled channel was the first to show where it fails. When one channel is at least 16 times as large as its neighbors in the slot, the format puts elements outside the tolerance that the default build keeps inside it.

We then sampled the public DeepSeek-V3 checkpoint ([results/real_weights.csv](../results/real_weights.csv)). In 2 of the 12 sampled experts of the last layer, the widest slots hold channel norms that are 22.0 and 29.0 times apart. In the other sampled layers the channel norms of a slot stay within a factor of 4.45. The sample and the counts are given in [6. Experiments](06-experiments.md#tolerance-of-the-fast-variant). The fast variant now adds one power-of-two exponent per expert and channel. In `ZMoeConfig` the field `slab_cs` adds the exponents, and `slab_q15` alone is the format without them.

## Techniques Borrowed from the Baseline

Where the baseline at its best configuration wins, it does so for three reasons, which are listed in [8. Lessons Learned](08-lessons-learned.md). One of them is its fine granule, which the grid experiment above covers. We tried the other two directly.

### Cacheable Weight Loads

The baseline gets repeated expert weights from the cache of an XCD, so we tried cacheable weight loads in Z-MoE. On the first system, Z-MoE with cacheable loads took 1.014 to 1.12 of its own time on rotated inputs, because a workgroup that sweeps a whole tile reads each weight byte once. The current kernel reuses the weights in a different way, through tiles of one expert that sweep in step and share one weight stream, as described in [4. Where the Time Goes](04-where-the-time-goes.md).

### Taller Tiles

A tile that holds all the rows of an expert streams no weight twice. On the first system we tried tiles of 256 rows at 1,024 to 4,096 tokens. They took 1.55 to 1.75 times the baseline's time.

We also tried the tile height one step above the one that the kernel's op picks. At 640 to 1,024 tokens of real routing this build gave ratios of 0.967 to 1.000. It was slower at 128 to 512 tokens and on uniform routing. At 512 tokens of real routing every tile of the taller build gets one workgroup, and 34 to 81 of the 256 workgroups own nothing. On uniform routing the plan and the bytes are the same in both builds, and the taller build is slower because its down phase has 14 passes where the shorter build has 8. `ZMoeOp` takes the tile height as the argument `bm`.

### Two Wavefronts per SIMD

A second wavefront on a SIMD could fill the gaps that the first one leaves in the [matrix unit](glossary.md#layer-and-device). Two measurements on day 5 showed that it adds nothing. In the first, the baseline with its two to four wavefronts kept the matrix unit as busy as our first kernel did, at 56 %. In the second, one stream reached 90 % in the gate and up sweep once all of its other instructions sat in the shadow of a matrix instruction. Later, on system B, a grid of 512 took 1.02 to 1.22 times the time at the kernel's own grid.

## Layout of Partial Outputs

### Slabs in 64-Byte Blocks

In the first layout a slab store consisted of 16 parts of 64 bytes, each of which was half of a 128-byte line. The trace shows that such a store stalled for 382 ticks when it was issued. Blocks of 64 bytes make every store one contiguous KiB. On the first system, however, the call then took 1.025 to 1.030 times as long at 4,096 balanced tokens. The stores now moved whole lines while the reducers read half lines, and in the trace the loop of the reducers took 2.27 times as many ticks per iteration. Row records of 128 bytes, which keep both sides on whole lines, gave a ratio of 0.975 to 0.979 and are the default. The code of the layout that lost is not in the published kernel.

### Storing h Instead of Partial Outputs

If h were written to memory and read back in place of the slabs, y would have one writer per token and column block, so there would be no slab and no reduction. We built this as a second kernel, which is correct and uses no atomics. On the first system it took 1.21 to 1.55 times the main kernel's time at 1 to 16 tokens of decode. The one writer of a token's output has to sweep all 8 experts of the token. At 1 token this was 128 steps of about 0.5 µs each. For the same call, the split down projection of the main kernel took 18 µs, and its flag wait and reduction added 6.4 µs. We know of no shape that would bring this design back, and the second kernel is not published.

## Smaller Experiments

| Idea | Result |
|---|---|
| A pass boundary without a gap at decode | Closing the gap completely would shorten a wavefront by 1.3 to 1.5 %, which is below our threshold of 2 %. This number is computed for system B. |
| A deeper load ring in every narrow pass | The ratio was 1.002 to 1.015 at 2 to 64 tokens of decode, where the deeper ring only moves busy time from one workgroup to another. Only 1-token decode gained. That part is in the default build, with a ratio of 0.957 to 0.959 on both systems. |
| One chain for pieces of 8 units | The ratio was 0.968 to 0.983 at 5 and 8 tokens, but 1-token decode, which never runs this chain, became 0.4 to 1.0 % slower. We do not know why a longer kernel slows those calls. |
| Row records of 256 bytes | The ratio was 1.017 at 4,096 balanced tokens on the first system. |
| The h scratch in blocks along K | In the trace its stores went from 69 to 29 ticks, and the time of the call did not change. Both were measured on the first system. |

Of the ideas in this table, the published kernel contains only the deeper ring at 1-token decode.

## See Also

- [8. Lessons Learned](08-lessons-learned.md) describes the measurements that changed what we believed.
- [4. Where the Time Goes](04-where-the-time-goes.md) describes the shared memory stream that the first group of ideas ran into.

---
<p align="right"><a href="06-experiments.md">&larr; previous</a> &nbsp;|&nbsp; <a href="README.md">Contents</a> &nbsp;|&nbsp; <a href="08-lessons-learned.md">next &rarr;</a></p>
