[Z-MoE](../README.md) / [Chapters](README.md) / 4. Where the time goes

# 4. Where the time goes: counted bytes at prefill, the tail of the cut at decode

On day 7 we counted the bytes of seven workload points. The default build of that day lost two of them at prefill, and there it moved 7 to 10 % more bytes between the L2 caches and memory than the baseline. It also lost 16- and 64-token decode, where the two kernels move the same bytes within 2.5 % and the largest part of the gap is the tail of the cut, in which the workgroups end one after the other. The code is the change that the count led to, the even layout of an expert's rows in [zmoe/kernel/cut.py](../zmoe/kernel/cut.py); the byte counts are made with [benchmarks/bytes/](../benchmarks/bytes/).

Systems A and B, held timing, a traced launch, a stamped build and a hold that is not counted (n.c.) are defined in [chapter 1](01-the-problem.md#how-to-read-the-numbers) and the [glossary](glossary.md#measuring).

## The workgroups share one memory stream

An idle workgroup is not capacity lost one for one, because the workgroups share one memory stream. Until day 6 we believed otherwise: we took a workgroup that ends early for wasted compute and tried to balance it away. In-kernel timestamps changed that (system B). At decode a down [pass](glossary.md#the-kernels-objects) costs 1.25 to 1.40 µs per [unit](glossary.md#the-kernels-objects) while every workgroup works and 0.77 to 0.83 µs in the [tail](glossary.md#the-schedule), when most have ended: the workgroups still at work run faster once the others have stopped. So part of what an idle workgroup leaves is taken up by the rest. Not all of it is: the last section of this chapter prices the tail of a decode call, in which the workgroups end one after the other, at 13 and 38 µs against the baseline.

## Counting the bytes: 7 to 10 % more where prefill loses

On day 7 we counted what a call sends through that stream, with the hardware counters at each XCD's L2 cache. We checked the count on kernels that read a known 2 GiB: it is 1.00001 of the true bytes. The table's keys name workload points: `m64dec` is 64 tokens of real decode routing, `m576real` real prefill routing, `m1024bal` balanced routing and `showcase` 4,096 balanced tokens.

| point | default, MB | half-size slabs, MB | baseline, MB | bytes, default / baseline | time, default / baseline |
|---|---|---|---|---|---|
| m4dec | 601 | - | 589 | 1.021 | 0.972 |
| m16dec | 1,792 | - | 1,765 | 1.015 | 1.053 |
| m64dec | 3,523 | 3,483 | 3,436 | 1.025 | 1.098 |
| m256dec | 4,998 | 4,854 | 4,845 | 1.032 | 0.969 |
| m576real | 5,435 | 5,291 | 5,074 | 1.071 | 1.058 |
| m1024bal | 6,836 | 6,604 | 6,225 | 1.098 | n.c. |
| showcase | 10,581 | 9,643 | 7,290 | 1.452 | 0.823 |

The bytes are counted (system B, one input per point, read plus written; [results/bytes.csv](../results/bytes.csv)); the third column, counted from 64 tokens up, is the default build with half-size slabs, the fast variant's format. The times are held runs of the same day on system B, before the even layout below; the ratios of record are in [chapter 6](06-experiments.md). At 1,024 balanced tokens the time ratio of system B is not counted.

Where the default of day 7 lost at prefill it moved 7 to 10 % more bytes than the baseline. At 576 real tokens the excess is larger than the time gap: 1.071 of the bytes for 1.058 of the time. At 1,024 balanced tokens the default moves 1.098 of the baseline's bytes, and the point's held ratio on system A is 1.049. Three parts of Z-MoE's bytes are ones the baseline does not move in that form, and Figure 4.1 draws them inside Z-MoE's bars. They do not add up to the excess: at 576 real tokens they are about 1,130 MB and the excess is 360 MB. In MB per call (computed from the plan and the count), with their share of Z-MoE's bytes:

| part of Z-MoE's bytes | m64dec | m576real | m1024bal | showcase |
|---|---|---|---|---|
| slabs, stored by the workers and loaded back by the reducers | 80 (2.3 %) | 264 (4.9 %) | 470 (6.9 %) | 1,879 (17.8 %) |
| x and h fetched again by later passes | 1 | 190 (3.5 %) | 177 (2.6 %) | 1,851 (17.5 %) |
| second tiles of an expert streaming its weights again | 23 | 678 (12.5 %) | 0 | 0 |

The first part is the price of a sum without atomics: the baseline adds into y inside an XCD's cache, and a [slab](glossary.md#the-kernels-objects) crosses memory twice. The fast variant halves it. The second is structural: a 128-row [tile](glossary.md#the-kernels-objects) takes 8 gate and up passes and 14 down passes, and every pass stages its operand again. The third was a defect, and the next section cures most of it.

<p align="center">
  <img src="fig/bytes.png" width="720" alt="Counted bytes per call at seven workload points for the default build, the build with half-size slabs and the baseline; three parts of Z-MoE's bytes are marked inside its bars, and two columns give the default's bytes and time over the baseline's.">
  <br>
  <sub><b>Figure 4.1.</b> On day 7 the default moved 7 to 10 % more bytes than the baseline where it lost at prefill; at 4,096 balanced tokens it moves 1.45 times the baseline's bytes and wins (counted, system B). Drawn by <a href="anim/bytes.py"><code>docs/anim/bytes.py</code></a>.</sub>
</p>

The balanced 4,096-token point is the opposite case. Every expert gets exactly 128 rows there, which is synthetic and the best case for an equal cut. Z-MoE moves 1.45 times the baseline's bytes and takes 0.82 of its time (system B), so bytes do not decide this point. The baseline's four row blocks per expert each ask for its weights, and the XCDs' caches serve 78 % of its requests; Z-MoE asks once per tile and reads every weight byte from memory. In the thread traces of this point Z-MoE's matrix units are busy 75 % of the call, the baseline's 56 % in its first kernel and 54 % in its second ([chapter 1](01-the-problem.md#what-that-costs-measured), [chapter 6](06-experiments.md#what-the-thread-traces-show-and-what-they-do-not)). Those shares do not multiply out to a speed, and we give no account of this point beyond them.

## An expert's tiles must sweep in step

The third part was news to us. At 576 real tokens, 29 of the call's 208 tiles are second or third tiles of an expert with more rows than one tile holds, and their weights came from memory a second time. Placement was not the cause: 27 of the 29 pairs sat on one XCD and started within 1.2 µs of each other (system B, in a stamped build). Speed was. The sorter put 64 rows into an expert's first tile and the rest into the second, and a K step takes longer the more of a tile's 16-row blocks hold real rows. The short tile ran ahead, and the lines it had pulled were gone from the XCD's cache when the long tile asked for them.

Expert 1 of that call has 66 rows ([results/in_step_expert.csv](../results/in_step_expert.csv)). Laid out as 64 + 2, its tiles finished gate and up at 652.8 and 491.8 µs. The default build now deals an expert's rows over its `n` tiles in turn (row `r` goes to tile `r % n`, position `r // n`): 33 + 33, and both finish at 536.4 µs. This is the even layout.

<p align="center">
  <img src="fig/in-step.gif" width="720" alt="An expert's 66 rows split as 64 and 2: the short tile reads through the weights faster and both tiles read them from memory. Dealt as 33 and 33, both read at the same speed and the second finds the weights in the cache.">
  <br>
  <sub><b>Figure 4.2.</b> Two tiles of one expert share its weights only when they sweep at the same speed: the call reads 4,820 MB where it read 5,276 MB (stamped build and counters, system B). Drawn by <a href="anim/in_step.py"><code>docs/anim/in_step.py</code></a>.</sub>
</p>

A pair in step keeps 91 to 93 % of the second weight stream out of memory (computed from the counts). Held, the call takes 0.964 of the old layout's time on A and 0.961 on B, with the same output bits: a row's arithmetic does not depend on its place in a tile, and a [reducer](glossary.md#the-kernels-objects) adds a token's routes in slot order. The even layout does not reach pairs that cross an XCD boundary, calls with more tiles than workgroups or the 128-row tiles of calls above 1,024 tokens. The fast variant goes further in the 64-row build. Where the even layout changes only the place of a row in its tile, lock-step row pieces cut an expert that holds several shares of work by rows into whole pieces on consecutive ranks of one XCD, which start its weight stream together ([chapter 3](03-the-kernel.md)).

With the even layout the 576-token call reads 4,820 MB where the baseline reads 4,981 MB, and the default build still takes 1.02 to 1.03 of the baseline's time there ([chapter 6](06-experiments.md)). What is left of that loss is not in the bytes, and we have no account of it.

Figure 4.3 shows the whole call, one row per launch id ([results/launch_timeline_m576.csv](../results/launch_timeline_m576.csv)): 48 ids own no tile and only reduce, and the last end of work moves from 1,006 to 979 µs.

<p align="center">
  <img src="fig/launch-timeline.png" width="720" alt="One row for each of the 256 launch ids of a real 576-token call, before and after the even layout: work, then the sum, with the wait for flags left empty between them. The tiles of 4 row blocks go from 45 to 22, and the last end of work from 1,006 to 979 microseconds.">
  <br>
  <sub><b>Figure 4.3.</b> With an expert's rows dealt evenly the heaviest class, tiles with four real row blocks, goes from 45 tiles to 22 (stamped build, system B). Drawn by <a href="anim/launch_timeline.py"><code>docs/anim/launch_timeline.py</code></a>.</sub>
</p>

## Decode: equal bytes, and a gap in the tail

At 16- and 64-token decode the two kernels move the same bytes within 2.5 %, yet Z-MoE takes 1.05 and 1.10 of the baseline's time. To find where, we stamped the phases of every workgroup on system B, assigned the counted bytes to them and set each window of the call against the time the baseline's two kernels take for as many bytes:

| µs of the held call, day 7 | m16dec | m64dec | m256dec, which Z-MoE won that day |
|---|---|---|---|
| gap to the baseline, held | +15.6 | +52.3 | -24.2 |
| tail: workgroups end one by one, device not full | +13.0 | +38.5 | +26.8 |
| start: launch ramp and plan | +8.6 | +4.0 | +5.2 |
| extra bytes (slabs, x) | +4.2 | +13.0 | +26.3 |
| gate and up while the device is full, against the baseline's first kernel | -11.6 | +9.4 | -92.6 |
| down while the device is full, against its second kernel | +2.4 | -0.7 | -0.2 |
| flag wait and sums after the last end of work | +2.6 | +1.9 | +1.7 |
| launch and synchronize, net of the baseline's time outside its two kernels (a remainder) | -3.7 | -13.8 | +8.7 |

The gaps are those of day 7's holds; in the table of record 256-token decode is a win on A and a tie on B. The lines below the first are computed ([results/decode_account.csv](../results/decode_account.csv)). Counter runs put Z-MoE 5 to 10 % further behind the baseline than held runs do, so we carried shares into the held call. The lines add up to the gap because the last is a remainder; the split itself moves with a scale that is uncertain by 3 to 8 %, and at 64 tokens the tail lies between 38 and 44 µs.

The tail is the cut. At 16 tokens the grid rule cuts each tile of 32 units into [pieces](glossary.md#the-kernels-objects) of 10, 11 and 11, and the workgroups with 11 units end 19.7 µs after the others. At 64 tokens one unit more costs 19.4 µs and a second piece 22.1 µs (stamps, system B).

<p align="center">
  <img src="fig/decode-account.png" width="720" alt="The gap to the baseline at 16-, 64- and 256-token decode as a waterfall of seven terms in microseconds; at 16 and 64 tokens the tail is the largest term.">
  <br>
  <sub><b>Figure 4.4.</b> At 16 and 64 tokens the largest part of the gap is the tail of the cut: +13.0 of +15.6 µs and +38.5 of +52.3 µs (computed, system B). Drawn by <a href="anim/decode_account.py"><code>docs/anim/decode_account.py</code></a>.</sub>
</p>

## Read next

- [6. Experiments](06-experiments.md): the table of record, point by point, with its method.
- [7. What did not work](07-what-did-not-work.md): the balancing levers that the shared stream left with little to return.

---
<p align="right"><a href="03-the-kernel.md">&larr; previous</a> &nbsp;|&nbsp; <a href="README.md">Contents</a> &nbsp;|&nbsp; <a href="05-using-it.md">next &rarr;</a></p>
