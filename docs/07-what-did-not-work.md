[Z-MoE](../README.md) / [Chapters](README.md) / 7. What did not work

# 7. What did not work, and why each idea failed

Four of the ideas we dropped tried to put idle workgroups to use, and an idle workgroup is not capacity lost one for one: the workgroups share one memory stream. The others are grouped by the reason they failed, each with the bound that made it look right and the measurement that stopped it. Several of those we built are still fields of `ZMoeConfig` in [zmoe/kernel/zmoe.py](../zmoe/kernel/zmoe.py), off by default.

These results hold for this kernel on the AMD Instinct MI355X, at DeepSeek-V3's layer shape with 4-bit weights. A ratio is the call with the idea over the call without it, held as [chapter 6](06-experiments.md) describes; below 1 is faster. A number is measured unless it says computed, and computed means a replay of stored timestamps or a model: a bound. [Chapter 1](01-the-problem.md#how-to-read-the-numbers) defines systems A and B and the first system; on the first system both variants were called in one process on one GPU.

## Balancing against a resource that every workgroup shares

The four ideas of this group met one fact: a [pass](glossary.md#the-kernels-objects) costs more with every workgroup at work than in the [tail](glossary.md#the-schedule) ([chapter 4](04-where-the-time-goes.md) has the microseconds). Three of the four were stopped by a replay and never built.

### A finished workgroup helps a late one

At decode the last workgroup ends its work 4 to 9 % of the call after the mean. A workgroup that is done could run the remaining down passes of a late one on its [XCD](glossary.md#the-layer-and-the-device). Perfect help gives 0.945 to 0.972 by compute-unit time; a replay gives 0.994 to 0.998 (both computed, timestamps of A and B). In-kernel timestamps of system B show why: a down pass costs 1.5 to 1.7 times as much with every workgroup at work as in the empty tail, so helpers take back what the late workgroups gain. Only one point pays in the replay, 576 tokens of real prefill routing: 0.946.

### Two workgroups on the heaviest tiles

At 576 tokens of real routing 15 to 67 of the 256 workgroups own nothing while the [tiles](glossary.md#the-kernels-objects) with four real row blocks end last. Two workgroups on each of the heaviest tiles would return 8.7 % if a pass cost the same at any load; the replay of system B's timestamps says 0.995 (both computed). In the launches of both systems at 512 to 768 tokens every whole tile runs 1.13 to 1.23 times as long with all 256 at work, so the tail moves to the next class of tile.

### A unit of 32 neurons

At 16-token decode a tile of 32 [units](glossary.md#the-kernels-objects) is cut 10 + 11 + 11, and the workgroups with 11 end last. We had put the gain of a half-size unit at 11 µs, 3.6 % of the call. The replay of system B's timestamps says 0.9986 before any cost and 0.9998 to 1.0046 after (all three computed). The cause is arithmetic: 64 half-units in three slices are 21 + 21 + 22, so the largest share is still 11 units. No unit size returns more than 0.9 %.

### Finished workgroups take over reduction shares

We built this one: a [reducer](glossary.md#the-kernels-objects) with nothing ready in its own share sums ready chunks of another. Stored timestamps put it at 0.94 to 0.95 at 1,536 and 3,072 tokens of real routing (computed); five runs on both systems measured 0.984 to 0.995, with unchanged output bits. After the last end of work 162 to 228 of the 256 reducers were still busy with their own shares. The code stayed on its branch.

## The grid

### A grid like the baseline's

Stream-K reads a grid equal to the tile count as the data-parallel kernel. So at the baseline's own grids, 2,560 to 35,840 workgroups where we launch 256, we expected the baseline's time. Every grid computed a correct y in 624 checked calls, and took 1.61 to 5.14 times the baseline's time on system B, with two points run again on A. At 4,096 tokens with balanced routing, in which every expert gets exactly 128 rows (synthetic, and the best case for an equal cut), the call with 35,840 workgroups took 13,996 µs, against 2,724 µs for the baseline and 2,233 µs at the kernel's own grid. In Figure 7.1 no dot lies below the one at the kernel's own grid.

<p align="center">
  <img src="fig/grid-sweep.png" width="720" alt="Eight small panels, one per workload point: the time of a call as a multiple of its time at the kernel's own grid of 256, on an axis that doubles from 1 to 8, against the workgroups launched, 256 to 35,840. Each panel has two dots at 256, the kernel's own grid and a grid forced to that number, and no dot lies below the one at the kernel's own grid. An orange line marks the baseline's time and two orange stems mark its grids.">
  <br>
  <sub><b>Figure 7.1.</b> A finer grid only costs: at all eight workload points every grid above the kernel's own 256 is slower, and at the baseline's grids the call takes 1.61 to 5.14 times the baseline's time (held, system B). Drawn by <a href="anim/grid_sweep.py"><code>docs/anim/grid_sweep.py</code></a>.</sub>
</p>

A unit cuts the reduction dimension of the down projection, so every extra [piece](glossary.md#the-kernels-objects) of a tile is one more full-width fp32 [slab](glossary.md#the-kernels-objects) to store and to sum: at 4,096 balanced tokens the slabs grow from 0.88 to 28.0 GiB per call (computed). The baseline's workgroups cut outputs and add atomically, so its fine grid moves no extra data. Matching it takes atomics, or units that cut outputs: another algorithm. In the code: the grid is the `grid` argument of a call, `g` in the kernel's own op `ZMoeOp`.

## Finer cost models for the cut

The cut in the kernel today weights tiles by cost and snaps to tile boundaries ([chapter 2](02-the-idea.md)). The first weighted cut, on day 2, had no snap. On the first system it took 1,458.7 µs where the equal cut took 1,282.7 µs at 1,024 tokens of uniform routing, because it split tiles that the equal cut leaves whole. Fits of busy time per workgroup explained most of its variance, so two finer models followed.

### Shares weighted by a factor per XCD

At 4,096 balanced tokens busy time spread 6.5 to 11.7 % across workgroups on three GPUs of the first system. A cut that weights the share of every workgroup by a factor for its XCD, taken from the busy times of the launch before, brought the spread to 4.1 to 5.6 %, never to the 3 % we wanted, and the call to 1.012 to 1.039. Every bent cut is a [seam](glossary.md#the-schedule). In the code: the fields `bal_on`, `bal_fb` and `bal_col`.

### A two-resource cost line and a cut by exact charge

A cost line of max(matrix time, time to stream its bytes) fitted stored busy times worse than the model in use: the residual rose 2.1 to 3.9 times at prefill (computed). A cut by exact charge did balance: busy max / mean fell from between 1.19 and 1.27 to between 1.08 and 1.15. The call paid 46 to 58 µs more plan time and read 0.960 to 0.972 at 3,072 tokens of real routing, one of the two points we had named. At the other, 1,536 tokens, holds on both systems are [not counted](glossary.md#measuring), and we report no ratio. A cheaper walk gave 0.990 to 0.991 at 3,072. The model's residual is 2 to 3 % by system and by draw, and it prices a seam too low: under the cheaper walk mean busy time rose 1.2 to 6.7 % where the model said 0.7 to 1.3 %. Neither is in the published kernel.

## Number formats

### Native 4-bit matrix instructions with fp8 activations

On the first system the scaled matrix instruction takes 4-bit weight codes as they are, with fp8 activations, at about twice the rate of the bf16 instruction the kernel uses. The prototype was correct for its quantization and slower: 107.9 against 90.1 µs at 1 token, 1,185.6 against 1,093.2 at 1,024 balanced. With every matrix instruction removed, a 2,048-token balanced launch went from 1,388.7 to 1,272.2 µs: arithmetic was 8 % of it, and that is all a faster instruction can win. The output also leaves 83 % of its elements outside our tolerance.

### Two fp8 terms per activation

Two fp8 terms per bf16 activation keep the native instruction and the tolerance: host arithmetic finds 0 elements outside it. They also spend the gain: on system B two scaled instructions, one per term, take as long as the four bf16 instructions they replace, so a gain would take a native instruction more than twice as fast. It never entered the kernel.

### Partial outputs in IEEE half precision

A slab in f16 is half the bytes of fp32. In one run on system B it took 0.934 of the default's time at 4,096 balanced tokens, ahead of the q15 format's 0.950. It fails 100 of the 350 rows of the correctness matrix, and its elements outside the tolerance are not rounding ties: each partial output is rounded to 11 significant bits, and an output element sums at least 8 of them. In the code: the field `slab_f16`.

### q15 partial outputs without channel exponents

q15 stores the 8 output channels of a slot (four adjacent columns in each of two neighboring 16-column blocks) in 16 bits each with one shared exponent, and it passed the correctness matrix on synthetic weights. A probe with one scaled channel showed the loss first: with a channel 16 times its slot neighbors or more, the format puts elements outside the tolerance that the default keeps inside. Then we sampled the public DeepSeek-V3 checkpoint ([results/real_weights.csv](../results/real_weights.csv)). In 2 of the 12 sampled experts of the last layer the widest slots hold channel norms 22.0 and 29.0 times apart; in the other sampled layers a slot stays within 4.45 ([chapter 6](06-experiments.md#the-fast-variants-tolerance-probed-with-one-scaled-channel) has the sample and the counts). The fast variant now adds one power-of-two exponent per expert and channel. In the code: `slab_cs` adds the exponents, and `slab_q15` alone is the format without them.

## Copying what makes the baseline fast

The baseline at its best configuration wins where it wins for three reasons ([chapter 8](08-what-eight-days-taught-us.md)). Its fine granule is the grid above; we tried the other two directly.

### Cacheable weight loads

An XCD's cache serves the baseline repeated expert weights. On the first system Z-MoE with cacheable loads took 1.014 to 1.12 of its own time on rotated inputs: a workgroup that sweeps a whole tile reads each weight byte once. The reuse came back another way: tiles of one expert that sweep in step share one weight stream ([chapter 4](04-where-the-time-goes.md)).

### A taller tile

A tile that holds all rows of an expert streams no weight twice. Tiles of 256 rows took 1.55 to 1.75 times the baseline's time at 1,024 to 4,096 tokens on the first system. One height above the rule's read 0.967 to 1.000 at 640 to 1,024 tokens of real routing and was slower at 128 to 512 tokens and on uniform routing. At 512 tokens of real routing every tile of the taller build gets one workgroup, and 34 to 81 of the 256 workgroups own nothing. On uniform routing plan and bytes are the same, and the taller build is the slower one: its down phase is 14 passes where the shorter build has 8. In the code: `ZMoeOp` takes the height as `bm`.

### A second instruction stream on each SIMD

A second wavefront on a SIMD could fill the gaps the first leaves in the [matrix unit](glossary.md#the-layer-and-the-device). Two measurements of day 5 said it adds nothing. The baseline with its two to four wavefronts kept the matrix unit as busy as our first kernel did, 56 %, and one stream reached 90 % in the gate and up sweep once every other instruction sat in the shadow of a matrix instruction. A grid of 512 later took 1.02 to 1.22 times the time at the kernel's own grid on system B.

## Partial outputs off the critical path

### A slab of 64-byte blocks

A slab store in the first layout was 16 pieces of 64 bytes, each half of a 128-byte line, and the trace shows it stalled 382 ticks at issue. Blocks of 64 bytes make every store one contiguous KiB, and the call took 1.025 to 1.030 at 4,096 balanced tokens on the first system. The stores now moved whole lines and the reducers read half lines: in the trace the reducers' loop took 2.27 times the ticks per iteration. Row records of 128 bytes keep both sides on whole lines, took 0.975 to 0.979 and are the default. In the code: the losing layout is `slab_blk=("sl",)`.

### The intermediate h as the partial output

If h crossed memory in place of slabs, y would have one writer per token and column block: no slab, no reduction. We built it as a second kernel, correct and without atomics. It took 1.21 to 1.55 times the main kernel's time at 1 to 16 tokens of decode on the first system. The one writer of a token's output sweeps all 8 experts of the token: 128 steps of about 0.5 µs at 1 token, against 18 µs for the split down projection plus 6.4 µs of flag wait and reduction. We know no shape that brings it back, and the second kernel is not published.

## Shorter kills

| Idea | What stopped it |
|---|---|
| A pass boundary without a gap at decode | Closed in full it shortens a wavefront 1.3 to 1.5 %, under our 2 % line (computed, B) |
| A deeper load ring in every narrow pass (`nla=True`) | 1.002 to 1.015 at 2 to 64 tokens of decode, where it only moves busy time from one workgroup to another. Only 1-token decode gained; that part is in the default and reads 0.957 to 0.959 on both systems |
| One chain for pieces of 8 units (`dpu=8`) | 0.968 to 0.983 at 5 and 8 tokens, but 1-token decode, which never runs it, slows 0.4 to 1.0 %; we do not know why a longer kernel slows those calls |
| Row records of 256 bytes (`slab_blk=("sl64",)`) | 1.017 at 4,096 balanced tokens (first system) |
| The h scratch in blocks along K (`slab_blk=("hk",)`) | Its stores fell from 69 to 29 ticks and the call did not move (trace and timing, first system) |

## Read next

- [8. What eight days taught us](08-what-eight-days-taught-us.md): the measurements that changed what we believed.
- [4. Where the time goes](04-where-the-time-goes.md): the shared memory stream behind the first group.

---
<p align="right"><a href="06-experiments.md">&larr; previous</a> &nbsp;|&nbsp; <a href="README.md">Contents</a> &nbsp;|&nbsp; <a href="08-what-eight-days-taught-us.md">next &rarr;</a></p>
