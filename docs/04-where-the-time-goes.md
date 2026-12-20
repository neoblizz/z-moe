[Z-MoE](../README.md) / [Documentation](README.md) / 4. Where the Time Goes

# 4. Where the Time Goes

On day 7 we counted the bytes that a call moves between the L2 caches and memory at seven workload points. The default build of that day lost two of the prefill points, and there it moved 7 to 10 % more bytes than the baseline. It also lost 16- and 64-token decode. At these two points Z-MoE and the baseline move the same number of bytes to within 2.5 %, and the largest part of the gap to the baseline is the tail of the cut, in which the workgroups end one after the other. The count led to the even layout of an expert's rows, which is implemented in [zmoe/kernel/cut.py](../zmoe/kernel/cut.py). The scripts that count the bytes are in [benchmarks/bytes/](../benchmarks/bytes/).

Systems A and B, held timing, a traced launch, a stamped build and a hold that is not counted (n.c.) are defined in [1. The Problem](01-the-problem.md#terms-and-conventions) and in the [Glossary](glossary.md#measurement).

## A Shared Memory Stream

The workgroups of a call share one memory stream, so an idle workgroup does not translate one for one into lost capacity. Until day 6 we regarded a workgroup that ends early as wasted compute, and we tried to remove this waste by balancing the load. In-kernel timestamps on system B changed this view. At decode a down [pass](glossary.md#kernel-objects) costs 1.25 to 1.40 µs per [unit](glossary.md#kernel-objects) while every workgroup is at work. In the [tail](glossary.md#schedule), when most of the workgroups have ended, it costs 0.77 to 0.83 µs per unit. The workgroups that are still at work run faster once the others have stopped, so they take up part of what an idle workgroup leaves. They do not take up all of it, and the last section of this chapter puts the tail of a decode call at 13 and 38 µs against the baseline.

## Byte Counts

On day 7 we counted what a call sends through this stream, using the hardware counters at the L2 cache of each XCD. We checked the count on kernels that read a known 2 GiB, and it came to 1.00001 of the true bytes. The keys in the first column of the following table name workload points. The key `m64dec` stands for 64 tokens of real decode routing, `m576real` for real prefill routing, `m1024bal` for balanced routing, and `showcase` for 4,096 balanced tokens.

| Point | Default (MB) | Half-size slabs (MB) | Baseline (MB) | Bytes, default / baseline | Time, default / baseline |
|---|---|---|---|---|---|
| m4dec | 601 | - | 589 | 1.021 | 0.972 |
| m16dec | 1,792 | - | 1,765 | 1.015 | 1.053 |
| m64dec | 3,523 | 3,483 | 3,436 | 1.025 | 1.098 |
| m256dec | 4,998 | 4,854 | 4,845 | 1.032 | 0.969 |
| m576real | 5,435 | 5,291 | 5,074 | 1.071 | 1.058 |
| m1024bal | 6,836 | 6,604 | 6,225 | 1.098 | n.c. |
| showcase | 10,581 | 9,643 | 7,290 | 1.452 | 0.823 |

The bytes in the table are the sum of the bytes read and the bytes written, counted on system B with one input per point ([results/bytes.csv](../results/bytes.csv)). The third column, which we counted from 64 tokens up, is the default build with half-size [slabs](glossary.md#kernel-objects), the slab format of the fast variant. The times are from held runs of the same day on the same system, before the even layout that the next section describes. The ratios of record are in [6. Experiments](06-experiments.md). At 1,024 balanced tokens the time ratio of system B is not counted.

The default build of day 7 moved 7 to 10 % more bytes than the baseline at the prefill points that it lost. At 576 real tokens the excess in bytes is larger than the gap in time, at 1.071 of the baseline's bytes against 1.058 of its time. At 1,024 balanced tokens the default build moves 1.098 of the baseline's bytes, and the held ratio of this point on system A is 1.049.

Z-MoE's bytes contain three parts that the baseline does not move in this form, and Figure 4.1 shows them inside Z-MoE's bars. These parts do not add up to the excess. At 576 real tokens they come to about 1,130 MB, whereas the excess is 360 MB. The following table gives the three parts in MB per call, with their share of Z-MoE's bytes. We computed them from the plan and from the count.

| Part of Z-MoE's bytes | m64dec | m576real | m1024bal | showcase |
|---|---|---|---|---|
| slabs, stored by the workers and loaded back by the reducers | 80 (2.3 %) | 264 (4.9 %) | 470 (6.9 %) | 1,879 (17.8 %) |
| x and h fetched again by later passes | 1 | 190 (3.5 %) | 177 (2.6 %) | 1,851 (17.5 %) |
| second tiles of an expert streaming its weights again | 23 | 678 (12.5 %) | 0 | 0 |

The first part is what the reduction without atomics costs. The baseline adds into y inside the cache of an XCD, whereas a slab is written to memory and read back. The fast variant halves this part. The second part is structural, because a 128-row [tile](glossary.md#kernel-objects) takes 8 gate and up passes and 14 down passes, and every pass stages its operand again. The third part was a defect, and the even layout of the next section removes most of it.

<p align="center">
  <img src="fig/bytes.png" width="720" alt="Bar chart of the counted bytes per call at seven workload points for the default build, the build with half-size slabs and the baseline. The build with half-size slabs has a bar at five of the points. Three parts of Z-MoE's bytes are marked inside its bars, and two columns give the bytes and the time of the default build relative to the baseline. One time ratio is not counted and is marked n.c.">
  <br>
  <sub><b>Figure 4.1.</b> Bytes moved per call by the default build, the build with half-size slabs and the baseline at seven workload points, counted on system B on day 7. The default build moved 7 to 10 % more bytes than the baseline at the prefill points that it lost, and at 4,096 balanced tokens it moves 1.45 times the baseline's bytes and wins. Drawn by <a href="anim/bytes.py"><code>docs/anim/bytes.py</code></a>.</sub>
</p>

The point with 4,096 balanced tokens, at which every expert receives exactly 128 rows, is the opposite case. Z-MoE moves 1.45 times the baseline's bytes and takes 0.82 of its time on system B, so the bytes do not decide this point. In the baseline each of the four row blocks of an expert requests the expert's weights, and the caches of the XCDs serve 78 % of the baseline's requests. Z-MoE requests the weights once per tile and reads every weight byte from memory. In the thread traces of this point the matrix units of Z-MoE are busy for 75 % of the call, against 56 % in the baseline's first kernel and 54 % in its second ([1. The Problem](01-the-problem.md#matrix-unit-utilization), [6. Experiments](06-experiments.md#thread-traces)). These shares do not multiply out to a speed, and we offer no explanation of this point beyond them.

## The Even Layout

The third part, the weights that the second tiles of an expert read again, was new to us. At 576 real tokens, 29 of the 208 tiles of the call are second or third tiles of an expert that has more rows than one tile holds, and the weights of these tiles were read from memory a second time. The placement of the tiles does not explain this, because in a stamped build on system B the two tiles of a pair ran on the same XCD and started within 1.2 µs of each other in 27 of the 29 pairs. The cause turned out to be that the two tiles read through the weights at different speeds. The sorter put 64 rows into the first tile of an expert and the remaining rows into the second, and a K step takes longer the more of the 16-row blocks of a tile hold real rows. The short tile therefore ran ahead, and the cache lines that it had loaded were no longer in the cache of the XCD when the long tile requested them.

Expert 1 of that call has 66 rows ([results/in_step_expert.csv](../results/in_step_expert.csv)). When they were laid out as 64 + 2, its two tiles finished gate and up at 652.8 and 491.8 µs. The default build now deals the rows of an expert over its `n` tiles in turn, so that row `r` goes to tile `r % n` at position `r // n`. We call this the even layout. It splits the rows of this expert as 33 + 33, and both of its tiles finish gate and up at 536.4 µs.

<p align="center">
  <img src="fig/in-step.gif" width="720" alt="Animation of the two tiles of an expert with 66 rows. When the rows are split as 64 and 2, the short tile reads through the weights faster and both tiles read them from memory. When the rows are dealt as 33 and 33, both tiles read at the same speed and the second tile finds the weights in the cache.">
  <br>
  <sub><b>Figure 4.2.</b> The gate and up sweeps of the two tiles of one expert in a real prefill call, before and after the even layout, from a stamped build and the hardware counters on system B. The two tiles share the weights of the expert only when they sweep at the same speed, and with the even layout the call reads 4,820 MB instead of 5,276 MB. Drawn by <a href="anim/in_step.py"><code>docs/anim/in_step.py</code></a>.</sub>
</p>

A pair of tiles that sweep in step keeps 91 to 93 % of the second weight stream out of memory, a share that we computed from the counts. In held timing the call takes 0.964 of the old layout's time on system A and 0.961 on B, and the output bits are the same. The bits do not change because the arithmetic of a row does not depend on its place in a tile, and a [reducer](glossary.md#kernel-objects) adds the routes of a token in slot order. The even layout does not reach pairs that cross an XCD boundary, calls with more tiles than workgroups, or the 128-row tiles of calls above 1,024 tokens.

In the 64-row build the fast variant goes further than the even layout, which changes only the place of a row in its tile. With lock-step row pieces, an expert that holds several shares of work is cut by rows into whole pieces on consecutive ranks of one XCD, and these pieces start the expert's weight stream together ([3. The Kernel](03-the-kernel.md)).

With the even layout the 576-token call reads 4,820 MB, whereas the baseline reads 4,981 MB. The default build still takes 1.02 to 1.03 of the baseline's time at this point ([6. Experiments](06-experiments.md)). What is left of this loss therefore does not come from the bytes, and we have no explanation for it.

Figure 4.3 shows the whole call with one row per launch id ([results/launch_timeline_m576.csv](../results/launch_timeline_m576.csv)). In this call 48 launch ids own no tile and only reduce, and the even layout moves the last end of work from 1,006 to 979 µs.

<p align="center">
  <img src="fig/launch-timeline.png" width="720" alt="Two timelines of a real 576-token call, before and after the even layout, with one row for each of the 256 launch ids, sorted by the end of their work. A row shows the work and then the sum, and the wait for flags between them is left blank. The number of tiles with 4 row blocks goes from 45 to 22, and the last end of work moves from 1,006 to 979 microseconds.">
  <br>
  <sub><b>Figure 4.3.</b> Timeline of the launch ids of a real prefill call before and after the even layout, sorted by the end of their work, from a stamped build on system B. With the rows of an expert dealt evenly, the heaviest class of tiles, those with four real row blocks, goes from 45 tiles to 22. Drawn by <a href="anim/launch_timeline.py"><code>docs/anim/launch_timeline.py</code></a>.</sub>
</p>

## The Decode Gap

At 16- and 64-token decode Z-MoE and the baseline move the same number of bytes to within 2.5 %. Z-MoE nevertheless takes 1.05 and 1.10 of the baseline's time at these points. To find where the time goes, we stamped the phases of every workgroup on system B, assigned the counted bytes to these phases, and compared each window of the call with the time that the two kernels of the baseline take for the same number of bytes. The following table shows the result.

| Term (µs of the held call) | m16dec | m64dec | m256dec |
|---|---|---|---|
| gap to the baseline, held | +15.6 | +52.3 | -24.2 |
| tail: workgroups end one by one, device not full | +13.0 | +38.5 | +26.8 |
| start: launch ramp and plan | +8.6 | +4.0 | +5.2 |
| extra bytes (slabs, x) | +4.2 | +13.0 | +26.3 |
| gate and up while the device is full, against the baseline's first kernel | -11.6 | +9.4 | -92.6 |
| down while the device is full, against its second kernel | +2.4 | -0.7 | -0.2 |
| flag wait and sums after the last end of work | +2.6 | +1.9 | +1.7 |
| launch and synchronize, net of the baseline's time outside its two kernels (a remainder) | -3.7 | -13.8 | +8.7 |

The gaps in the first row come from the holds of day 7. Z-MoE won 256-token decode on that day, and in the table of record this point is a win on system A and a tie on B. The rows below the first are computed ([results/decode_account.csv](../results/decode_account.csv)). Runs under the hardware counters put Z-MoE 5 to 10 % further behind the baseline than held runs do, so we carried the terms into the held call as shares. The rows add up to the gap because the last row is a remainder. The split itself depends on a scale that is uncertain by 3 to 8 %. At 64 tokens, for example, the tail lies between 38 and 44 µs.

The tail is a consequence of how the work is cut. At 16 tokens the grid rule cuts each tile of 32 units into [pieces](glossary.md#kernel-objects) of 10, 11 and 11 units. The workgroups with 11 units end 19.7 µs after the others. At 64 tokens one more unit costs 19.4 µs and a second piece costs 22.1 µs. These times are from in-kernel timestamps on system B.

<p align="center">
  <img src="fig/decode-account.png" width="720" alt="Three waterfall charts of the gap to the baseline at 16-, 64- and 256-token decode, each split into seven terms in microseconds. At 16 and 64 tokens the tail is the largest term. In the third chart the gap is negative, because Z-MoE won that point in these held runs.">
  <br>
  <sub><b>Figure 4.4.</b> The gap to the baseline at three decode points, split into seven computed terms, in µs of the held call of day 7 on system B. The tail of the cut is the largest part of the gap at 16 tokens, with +13.0 of +15.6 µs, and at 64 tokens, with +38.5 of +52.3 µs. Drawn by <a href="anim/decode_account.py"><code>docs/anim/decode_account.py</code></a>.</sub>
</p>

## See Also

- [6. Experiments](06-experiments.md) gives the table of record point by point and describes its method.
- [7. What Did Not Work](07-what-did-not-work.md) describes the load-balancing ideas that returned little because the workgroups share one memory stream.

---
<p align="right"><a href="03-the-kernel.md">&larr; previous</a> &nbsp;|&nbsp; <a href="README.md">Contents</a> &nbsp;|&nbsp; <a href="05-using-it.md">next &rarr;</a></p>
