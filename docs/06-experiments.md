[Z-MoE](../README.md) / [Chapters](README.md) / 6. Experiments

# 6. Against the baseline at its best: the table, and how it was measured

Against the baseline at its best configuration the default build wins 15 of the 23 standard points that are counted on system A, ties 1 and loses 7 (14, 2 and 6 of 22 on B), and the losses are calls of 16 to 1,024 tokens. The loop that times a point is `held` in [benchmarks/held.py](../benchmarks/held.py), and every row is in [results/table_of_record.csv](../results/table_of_record.csv).

[Chapter 1](01-the-problem.md#how-to-read-the-numbers) and the [glossary](glossary.md#measuring) define systems A and B, the first system, and what a traced launch or a stamped build can show; this chapter has the method in full. Days 9 and 10 are the release check, when we ran the scripts and tests from the published tree; the benchmark scripts that changed after day 9 ran again on day 10.

## The device, the software and the inputs

| condition | value |
|---|---|
| device | AMD Instinct MI355X: 256 compute units on 8 dies (XCDs), 4 matrix units per compute unit |
| systems | A and B; a number of days 1 to 5 that comes from the first system says so |
| software | FlyDSL 0.6.0 at commit `c9220c476479b87b2cfcd5fac37878896a23be17`, unmodified; LLVM at `e2ce52c885` with the eight patches FlyDSL ships and without the patch in [compiler_patches/](../compiler_patches/); ROCm 7.2.0; PyTorch 2.14.1 built for ROCm 7.2; rocprofv3 1.1.0 and its trace decoder 0.1.6 for traces and byte counts |
| layer | DeepSeek-V3's shape: 256 experts, 8 per token, hidden width 7,168, intermediate width 2,048; MXFP4 weights, bf16 activations |
| weights | synthetic, drawn from seeds, in every timing run |
| routing | balanced (every expert the same number of rows), uniform, or real |
| workload points | named by token count and routing: `m64dec` is 64 tokens with real decode routing, `m1024real` is 1,024 tokens of real prefill, `uni` and `bal` stand for uniform and balanced routing; `showcase` is 4,096 tokens with balanced routing, in which every expert gets exactly 128 rows: synthetic, and the best case for an equal cut |
| baseline | FlyDSL's two-stage MoE kernel `moe_2stage_a16wmix`: a sorter, a kernel for gate and up, and a kernel for down that adds into y with atomics |
| not reported | measurements of the device itself; this text gives times, bytes and thread traces of the two kernels |

"Real" routing is a replay of the expert ids that Qwen3-30B-A3B (128 experts, 8 per token) chose while it read long coding sessions: consecutive tokens of user text and tool results for a prefill point, tokens at assistant positions for a decode point. The recorded file holds 1,070 assistant positions from six of its ten sessions, and every decode point draws from that pool ([benchmarks/routing/README.md](../benchmarks/routing/README.md)). Each source expert stands for two of the 256 experts here, picked at random per routed token, so the skew is a real model's and the routing is not DeepSeek-V3's own.

## What a hold times

We time a kernel by calling it back to back for 6 s and keeping the last 60 %: read the clock, call the layer, synchronize, read the clock. That is a hold. The call is the whole call a user issues: for Z-MoE one launch up to 256 tokens and two above, for the baseline its sorter and its two kernels. One run holds the default build, the fast variant, a second copy of the default and the baseline at its best configuration, one after the other on one GPU, in two rounds with the order rotated; each hold rotates 8 routing draws on two sets of weights. A ratio is Z-MoE's mean call over the baseline's, formed in each round and averaged, so below 1 is faster. The second copy of the default says what the run can resolve: a ratio is a win or a loss only when it is further from 1 than `max(0.01, 2 * |A/A - 1|)`, and a tie otherwise. A queued hold issues 58 calls unchecked, then checks and synchronizes once, as a serving engine does, and divides the time by 58.

On system B a mean resolves about 0.3 %, and a level against the baseline moves about 2 % with the routing draws.

## Every standard point, on two systems

The tables below have one row per workload point, and Figure 6.1 shows how a row becomes a dot.

<p align="center">
  <img src="fig/reading.gif" width="720" alt="A chart of the 25 standard points in four groups, for the default build on system A. Each dot is Z-MoE's time divided by the baseline's in the same run, on an axis from 0.75 to 1.15. Fifteen dots lie left of 1, one gray dot inside the gray tie band and seven to the right. Two lines have no dot and the letters n.c. at their right end: their ratios are not counted.">
  <br>
  <sub><b>Figure 6.1.</b> One dot is Z-MoE's time over the baseline's in the same run (system A, default build): left of 1 is faster, and inside the gray band is a tie. A ratio that is not counted has no dot, and the letters n.c. stand at the right end of its line. Drawn by <a href="anim/reading.py"><code>docs/anim/reading.py</code></a>.</sub>
</p>

Cells read A | B, and every time is a mean per call. W, T and L mark a win, a tie and a loss for Z-MoE, and a star a point outside the 25 standard ones. A cell reads n.c. where a time or a ratio is not counted; the paragraph under the tables names them. The last table repeats decode points queued. The source is [results/table_of_record.csv](../results/table_of_record.csv), which also has medians; `python3 results/summarize.py` recounts it.

| real prefill | default, µs | baseline, µs | default / baseline | fast / baseline | fast / default |
|---|---|---|---|---|---|
| m512real | 800.9 \| 793.9 | 852.8 \| 850.0 | 0.939 W \| 0.934 W | 0.929 W \| 0.919 W | 0.989 \| 0.984 |
| m576real* | 911.6 \| 913.6 | 892.9 \| 887.2 | 1.021 L \| 1.030 L | 1.004 T \| 1.003 T | 0.983 \| 0.974 |
| m640real* | 920.8 \| 915.5 | 922.0 \| 914.1 | 0.999 T \| 1.002 T | 0.984 W \| 0.978 W | 0.986 \| 0.976 |
| m768real | 971.4 \| 955.1 | 1015.3 \| 1006.2 | 0.957 W \| 0.949 W | 0.944 W \| 0.934 W | 0.987 \| 0.984 |
| m1024real | 1148.2 \| 1134.2 | 1194.5 \| 1171.0 | 0.961 W \| 0.969 W | 0.910 W \| 0.908 W | 0.947 \| 0.937 |
| m1536real | n.c. \| n.c. | 1564.2 \| 1514.7 | n.c. \| n.c. | 0.927 W \| 0.949 W | n.c. \| n.c. |
| m2048real | 1772.7 \| 1786.3 | 1840.3 \| 1827.7 | 0.963 W \| 0.977 W | 0.933 W \| 0.942 W | 0.969 \| 0.964 |
| m3072real | 2387.8 \| 2409.1 | 2469.9 \| 2450.5 | 0.967 W \| 0.983 W | 0.941 W \| 0.955 W | 0.974 \| 0.972 |
| m4096real | n.c. \| n.c. | 3089.0 \| 3073.4 | n.c. \| n.c. | 0.967 W \| 0.953 W | n.c. \| n.c. |

| real decode | default, µs | baseline, µs | default / baseline | fast / baseline | fast / default |
|---|---|---|---|---|---|
| m1dec | 61.5 \| 62.4 | 69.8 \| 69.9 | 0.881 W \| 0.894 W | 0.881 W \| 0.892 W | 1.000 \| 0.998 |
| m2dec* | 88.8 \| 90.4 | 91.6 \| 92.5 | 0.969 W \| 0.978 W | 0.969 W \| 0.978 W | 1.000 \| 1.000 |
| m4dec | 129.1 \| 130.6 | 134.9 \| 135.5 | 0.957 W \| 0.964 W | 0.957 W \| 0.963 W | 1.000 \| 0.999 |
| m16dec | 300.0 \| 302.7 | 285.9 \| 288.9 | 1.049 L \| 1.048 L | 1.050 L \| 1.048 L | 1.000 \| 1.000 |
| m64dec | 572.3 \| 576.9 | 519.4 \| 525.8 | 1.102 L \| 1.097 L | 1.052 L \| 1.056 L | 0.955 \| 0.962 |
| m256dec | 764.8 \| 776.8 | 779.5 \| 783.4 | 0.981 W \| 0.992 T | 0.958 W \| 0.968 W | 0.977 \| 0.976 |

| uniform | default, µs | baseline, µs | default / baseline | fast / baseline | fast / default |
|---|---|---|---|---|---|
| m1uni | 61.5 \| 62.4 | 68.6 \| 69.7 | 0.898 W \| 0.896 W | 0.898 W \| 0.895 W | 1.001 \| 0.999 |
| m4uni | 136.5 \| 139.3 | 140.3 \| 142.5 | 0.973 W \| 0.978 W | 0.973 W \| 0.977 W | 1.000 \| 1.000 |
| m16uni | 383.4 \| 386.8 | 378.5 \| 381.8 | 1.013 L \| 1.013 L | 1.012 L \| 1.013 L | 0.999 \| 1.000 |
| m64uni | 773.2 \| 783.6 | 768.3 \| 776.5 | 1.006 T \| 1.009 T | 1.005 T \| 1.006 T | 0.999 \| 0.997 |
| m256uni | 959.0 \| 971.5 | 913.7 \| 923.4 | 1.050 L \| 1.052 L | 1.037 L \| 1.040 L | 0.988 \| 0.989 |
| m512uni | 999.4 \| 1010.2 | 943.6 \| 946.1 | 1.059 L \| 1.068 L | 1.047 L \| 1.067 L | 0.988 \| 0.999 |
| m1024uni | 1142.7 \| 1141.8 | 1276.7 \| 1253.2 | 0.895 W \| 0.911 W | 0.880 W \| 0.892 W | 0.984 \| 0.979 |
| m2048uni | 1568.2 \| 1517.3 | 1906.9 \| 1867.0 | 0.822 W \| 0.813 W | 0.806 W \| 0.792 W | 0.980 \| 0.975 |
| m4096uni | 2973.1 \| 2929.7 | 3204.1 \| 3135.2 | 0.928 W \| 0.934 W | 0.886 W \| 0.892 W | 0.955 \| 0.955 |

| balanced | default, µs | baseline, µs | default / baseline | fast / baseline | fast / default |
|---|---|---|---|---|---|
| m256bal | 934.2 \| 948.9 | 903.7 \| 912.5 | 1.034 L \| 1.040 L | 1.027 L \| 1.032 L | 0.993 \| 0.993 |
| m1024bal | 1035.9 \| 1053.9 | 987.1 \| n.c. | 1.049 L \| n.c. | 1.016 L \| n.c. | 0.969 \| 0.968 |
| m2048bal | 1366.8 \| 1389.8 | 1571.6 \| 1590.9 | 0.870 W \| 0.874 W | 0.834 W \| 0.842 W | 0.958 \| 0.964 |
| showcase | 2197.9 \| 2200.3 | 2701.0 \| 2679.2 | 0.814 W \| 0.821 W | 0.774 W \| 0.785 W | 0.951 \| 0.956 |

| queued | default, µs | baseline, µs | default / baseline | fast / baseline | fast / default |
|---|---|---|---|---|---|
| m1dec | 41.4 \| 41.7 | 45.6 \| 44.8 | 0.907 W \| 0.929 W | 0.907 W \| 0.929 W | 1.0005 \| 1.0002 |
| m2dec* | 68.9 \| 69.4 | 67.6 \| 67.2 | 1.020 L \| 1.033 L | 1.019 L \| 1.033 L | 0.999 \| 1.000 |
| m4dec | 109.1 \| 109.9 | 112.0 \| 111.2 | 0.974 W \| 0.988 W | 0.975 W \| 0.989 W | 1.0005 \| 1.0005 |
| m16dec | 281.1 \| 282.2 | 266.4 \| 266.4 | 1.055 L \| 1.059 L | 1.055 L \| 1.059 L | 1.000 \| 1.000 |
| m64dec | 552.9 \| 555.5 | 496.9 \| 498.7 | 1.113 L \| 1.114 L | 1.063 L \| 1.071 L | 0.955 \| 0.962 |
| m256dec | 748.0 \| 755.4 | 759.5 \| 760.6 | 0.985 W \| 0.993 T | 0.960 W \| 0.968 W | 0.974 \| 0.975 |
| m1uni | 41.4 \| 41.7 | 45.7 \| 44.9 | 0.906 W \| 0.929 W | 0.906 W \| 0.929 W | 1.000 \| 1.000 |

By batch size (default build, system A, synchronized calls): Z-MoE wins the standard prefill points from 512 tokens up, where five are counted and two are not, and decode of 1, 2 and 4 tokens. It loses in the middle: decode of 16 and 64 tokens, uniform routing of 16, 256 and 512, balanced routing of 256 and 1,024. The fast variant turns none of the seven around; it brings 64-token decode from 1.102 to 1.052. A serving engine queues its decode calls, and there one more point changes sides: 2-token decode, a win synchronized, is a loss at 1.020 on A and 1.033 on B.

Over the 25 standard synchronized points the default build counts 15 / 1 / 7 of 23 on A and 14 / 2 / 6 of 22 on B (wins / ties / losses), the fast variant 17 / 1 / 7 of 25 and 17 / 1 / 6 of 24. By median the default would count 14 / 2 / 7 of 23 on A.

In five holds of the runs of record the mean time was an artifact of the hold and not a property of the kernel held. We report no time and no ratio for them. The test reads the round means of a hold, never a ratio, and applies to the baseline's holds as to Z-MoE's. Four are the default build's holds at m1536real and at m4096real, on both systems: there the default has no time and no ratio to the baseline, and the fast variant has no ratio to the default. The fast variant's own holds at those two points are counted, and so are its ratios to the baseline. The fifth is the baseline's hold at m1024bal on system B, where neither build has a ratio to the baseline. That leaves six ratios to the baseline without a value: two of the default on A, three of the default and one of the fast variant on B. The default's counts are therefore of 23 on A and of 22 on B, the fast variant's of 25 and of 24. Below 27 tokens the fast variant runs the default build.

<p align="center">
  <img src="fig/results.png" width="720" alt="A dot chart of the 25 standard points in four groups: real prefill, real decode, uniform and balanced, whose last row is the 4,096-token balanced call. The axis is Z-MoE's time over the baseline's from 0.75 to 1.15, with a gray tie band around 1.00. Every point has two lines, circles for system A above diamonds for system B, blue for the default build and green for the fast variant. Gray marks are ties. A ratio that is not counted has no mark, and the letters n.c. stand at the right end of its line. Below 27 tokens a line has one mark, because the fast variant runs the default build there.">
  <br>
  <sub><b>Figure 6.2.</b> Every standard point as Z-MoE's time over the baseline's. The losses sit at 16- and 64-token decode, at uniform routing of 16, 256 and 512 tokens and at balanced routing of 256 and 1,024 tokens. A ratio that is not counted has no mark, and the letters n.c. stand at the right end of its line. Drawn by <a href="anim/results.py"><code>docs/anim/results.py</code></a>.</sub>
</p>

## The rules held timing grew, each with its incident

The method above is the sum of seven rules, and each has its incident. The first five incidents happened on the first system:

- Hold every arm and never interleave: one schedule change read 0.910 of the old time interleaved and 0.934 to 0.937 held (day 5).
- Give all arms one arena: two instances of one build differed by as much as 1.9 % in separate arenas and by 0.05 % in a shared one (day 5).
- Run the baseline at its best configuration: two caller arguments that we had not tried were worth 3 to 16 % to it, and our 12 wins of 20 points became 6 of 22, then 3 of 22 (days 2 and 3).
- Rotate the inputs: at 1 token one repeated input hides a cache effect, and on rotated inputs the baseline took 1.13 to 1.14 of its time on the repeated one, Z-MoE 1.07 (day 2).
- Time decode synchronized and queued: at 1 token we read 1.044 of the baseline's time synchronized and 1.128 queued (day 2).
- Let the same build against itself set the resolution: on B the copy of the default read 0.989 of the default at 4,096 balanced tokens in both rounds (day 8). A ratio of that row is a win or a loss only when it is more than 2.1 % from 1.
- Let the mean decide: the 8 draws of a hold differ in work, and a build against itself read 0.974 to 0.978 by median and 0.998 to 0.999 by mean at m1024real (day 6).

The baseline's best configuration follows a rule in the token count, found by coordinate descent over its caller's arguments on 6 to 48 rotated draws per point. The rule names two to four candidates per token count, the baseline's own defaults among them. Every run holds all of them for each of its points, and the fastest by mean counts. In the runs of record the same candidate won on both systems (column `baseline_config` of the table of record):

| argument of the baseline | the configuration that counted |
|---|---|
| tile height | 16 up to 64 tokens, 32 from 512; at 256 tokens 32 with real routing and 16 with uniform or balanced |
| first kernel, tile width | 256 wherever the tile height is 32; 64 with a 4-way split of the reduction dimension at 16 and 64 tokens; the baseline's own choice elsewhere |
| second kernel | a tile width of 128 at 1 and 2 tokens, a reduction tile of 128 from 4 tokens, an XCD swizzle of 4 from 512 tokens |
| weight loads | set to non-temporal in both kernels at 1, 2 and 4 tokens and in the second kernel at 16; set to cached in both with real routing from 512 to 1,536 tokens and at 1,024 uniform tokens; the baseline's own choice elsewhere |

It is a descent and not a full search: 8, 32 and 128 tokens were interpolated, and no point is a proven optimum. At 1 token a check after the descent found the tile width of the second kernel worth 1.6 % more to the baseline (first system), and the configuration that counted has it.

Two methods gave two answers once. On day 5, on one build within one hour, held timing counted 11 wins, 1 tie and 10 losses on 22 points (system A; 13, 1 and 11 on all 25), and our earlier method, one ratio per rotated draw, 4, 3 and 15 on the same 22. They differ at seven points, and we did not examine why.

## The best point and the worst, side by side

For the default build the largest loss is 64-token decode with real routing, and the largest win is 4,096 balanced tokens on A; on B, 2,048 uniform tokens read 0.813, ahead of its 0.821. Both points get the same rows:

| | 4,096 balanced, A | 4,096 balanced, B | m64dec, A | m64dec, B |
|---|---|---|---|---|
| default, µs per call | 2,197.9 | 2,200.3 | 572.3 | 576.9 |
| fast, µs per call | 2,089.7 | 2,103.2 | 546.6 | 555.0 |
| baseline, µs per call | 2,701.0 | 2,679.2 | 519.4 | 525.8 |
| default / baseline | 0.814 | 0.821 | 1.102 | 1.097 |
| fast / baseline | 0.774 | 0.785 | 1.052 | 1.056 |
| queued, default / baseline | | | 1.113 | 1.114 |
| queued, fast / baseline | | | 1.063 | 1.071 |
| counted bytes per call, default / baseline, MB (B only) | | 10,581 / 7,290 | | 3,523 / 3,436 |
| flag wait, % of compute-unit time (timestamps, B only) | | 0.00 | | 9.23 |

At 4,096 balanced tokens every expert gets exactly 128 rows, so the plan is 256 equal [tiles](glossary.md#the-kernels-objects) of 128 rows on 256 workgroups, one per compute unit. A stamped build gives the structure of the call on system B: the span is 2,171.5 µs, of which a compute unit is busy 1,923.2 µs (median), with 88.4 % of compute-unit time in work and 9.13 % in the reduction. The ratio was 0.937 for the first complete kernel on day 4 (first system, so not comparable), 0.821 on day 5 (A) and 0.814 | 0.826 on day 6.

At 64 tokens, real routing makes about 145 tiles, and the grid rule does not align a call of 129 to 153: too many for two workgroups per tile, too few to keep 256 busy with one each. A call of 146 tiles ([results/plans_decode.json](../results/plans_decode.json)) is cut into shares of 18 or 19 [units](glossary.md#the-kernels-objects), 1.54 [pieces](glossary.md#the-kernels-objects) per workgroup, and the workgroups end one after the other. They spend 9.23 % of compute-unit time waiting for flags, where the workgroups of 4,096 balanced tokens spend 0.00 %, and the bytes are the baseline's within 2.5 %. The fast variant recovers about half of the gap and changes the output bits; we found no cure that keeps them.

## Where else it loses, and why the baseline wins there

The fast variant does not turn the other losses around. With it 16-token decode stays at 1.05 of the baseline's time; uniform routing at 16, 256 and 512 tokens at 1.01, 1.04 and 1.05 to 1.07; balanced routing at 256 tokens at 1.03 and at 1,024 tokens at 1.02 (A; on B the ratio is not counted).

Our reading is that the baseline wins these points by how it cuts. Its workgroups cut outputs (the intermediate by neuron block in the first kernel, the output by column block in the second) and combine the top-k with atomic adds, so a finer grid moves no extra data. At 64 tokens it launches 9,216 and 8,064 workgroups where Z-MoE launches 256. Those short workgroups keep every XCD streaming to the end of the call, and repeated weights come from an XCD's cache: without it the baseline takes 1.14, 1.25 and 1.32 of its time at 1,024, 2,048 and 4,096 real tokens (day 3, first system). A Z-MoE unit carries all three products, so a unit boundary cuts the reduction dimension of the down projection, and every extra piece of a tile is one more full-width [slab](glossary.md#the-kernels-objects) to store and to sum. [Chapter 4](04-where-the-time-goes.md) counts both effects: the tail of the cut at decode, and 7 to 10 % more bytes at mid-size prefill before the even layout.

## Limits you should know before serving with it

The numbers of this chapter are for one layer on a GPU that runs nothing else. Five limits follow from how the kernel is built and from what we did not run.

- The default build assumes that no other waiting kernel shares the GPU. Kernels that do not wait (attention, GEMMs, the baseline) only make a launch slower. A second Z-MoE launch can hold compute units with waiting reducers and starve the workers of the first: a flag wait then meets its deadline of 2.0 s, and the host relaunches the call or raises an error. It never returns a partly written y. Two processes that run this layer on one GPU pass `share_n=2` to the module ([zmoe/nn.py](../zmoe/nn.py)), which has no deadline by construction for two launches that both use it: 0 in 39,677 launches of two processes.
- Every timing is one layer called back to back with synthetic weights, and no end-to-end model run exists. Real weights with real inputs were not run: the only real ones we read are 72 of the 14,848 experts of the public DeepSeek-V3 checkpoint, sampled to test the fast variant's number format. On a layer like that checkpoint's last the fast variant does not claim the default's tolerance ([the probe below](#the-fast-variants-tolerance-probed-with-one-scaled-channel)).
- The recorded routing is another model's, mapped onto the 256 experts of this layer ([above](#the-device-the-software-and-the-inputs)).
- What the design assumes about the device is listed in [chapter 3](03-the-kernel.md#what-the-design-assumes-about-the-device). If the order in which launch ids start or the visibility of a flag store were not as assumed, a user would see the first limit's case: a flag wait meets its deadline and the call is relaunched or raises, with no partly written y. The two assumptions about local memory are covered in the source, by the waits and barriers they require and by a static check on a build's final instructions ([zmoe/kernel/checks/](../zmoe/kernel/checks/)). Before they were, a launch next to another process could return a wrong y with status 0; the counts since the fixes are under [correctness](#correctness-350-rows-0-fail-the-same-bits-on-both-systems).
- Other shapes were not run at the last state. On days 2 and 3 a tensor-parallel shard and an expert-parallel split won at none of their points with real routing, and two other model shapes read 0.949 to 1.105 of the time of a baseline not yet at its best configuration (first system); none was run again.

## What the thread traces show, and what they do not

We traced Z-MoE and both kernels of the baseline at 4,096 balanced tokens on system B within the same minutes, and a second parser reproduced every figure below (the recipe is in [benchmarks/trace/](../benchmarks/trace/)).

There is no idle gap: 0 holes on the 256 compute units, and on a traced compute unit the four wavefronts are out of the decoder's EXEC and STALL states together for at most 2.05 µs. The traces also show the STALL color over 48 % of the work phase, 44 % with the fast variant. On day 4 we had read that color as saturation ([chapter 3](03-the-kernel.md#everything-else-rides-in-the-shadow-of-a-matrix-instruction) has what counting showed instead), and after day 5 we read it as lost time. Most of it is not lost time, as three calibration kernels captured with the same recipe show ([results/trace_calibration.csv](../results/trace_calibration.csv)):

| kernel | matrix unit busy | drawn as EXEC / STALL |
|---|---|---|
| K1: nothing but back-to-back matrix instructions | 99.40 % | 25.53 / 73.97 % |
| K2: the K-step mix of the 4,096-token balanced call, operands hot | 93.37 % | 47.48 / 50.63 % |
| K3: the same mix with the weight stream | 93.02 % | 49.17 / 48.78 % |
| Z-MoE's sweeps at 4,096 balanced tokens | 94.13 % | STALL 47.00 % |
| Z-MoE's work phase: the sweeps and the time between passes | 82.86 %; idle 17.14 %, 5.17 points inside the sweeps and 11.98 between passes | 47.91 / 48.33 %, with 3.73 % WAIT and 0.02 % IDLE; 40.38 points of the STALL inside matrix instructions |
| the fast variant's work phase | idle 14.60 % | STALL 44.0 % |

<p align="center">
  <img src="fig/calibration.png" width="720" alt="The share of ticks a trace draws as STALL next to the busy share of the matrix unit, for three calibration kernels and Z-MoE's sweeps: the kernel of nothing but matrix instructions is 99.4 percent busy and drawn 74 percent STALL.">
  <br>
  <sub><b>Figure 6.3.</b> The STALL color is what a saturated matrix unit looks like: a loop of nothing but matrix instructions is drawn 74 % STALL, and Z-MoE's sweeps show no more of it than a calibration kernel of the same mix. Drawn by <a href="anim/calibration.py"><code>docs/anim/calibration.py</code></a>.</sub>
</p>

A wavefront that keeps its matrix unit saturated is drawn as STALL whenever it has nothing else to issue in the 16 ticks a matrix instruction holds the unit: 40 of the 48 points are such cycles. Scalar filler would repaint them as EXEC without gaining a tick, and we added none.

Lost time is the idle share of the matrix units: 17 % of the work phase's ticks for Z-MoE, 5 points inside the sweeps and 12 between passes, most of them in the stores to the slab (fast: 15 %). Over the whole call a Z-MoE matrix unit is busy 75 % of the time, one of the baseline 56 % in its first kernel and 54 % in its second (wall clock, mean of 32 traced compute units; [results/matrix_units_summary.csv](../results/matrix_units_summary.csv)). Our goal was a trace with no idle gaps and no stalls outside the reduction. The first half is met; the second is not, whether a stall means the color or an idle matrix unit.

## Balance: met at 4,096 balanced tokens, not on real routing

Balance here is the busy time per compute unit, from a stamped build (system B, the kernel of day 6, the kernel's own grid; [results/balance.csv](../results/balance.csv)):

| point | spread device-wide, (max - min) / median | max / mean | flag wait, % of compute-unit time |
|---|---|---|---|
| showcase | 3.18 % | 1.018 | 0.00 |
| m1536real | 51.8 % | 1.212 | 6.30 |
| m3072real | 53.7 % | 1.218 | 5.18 |
| m64dec | 20.1 % | 1.101 | 9.23 |

Our goal was busy time equal within a few percent. At 4,096 balanced tokens it is met in the record, at a max / mean of 1.018 and a spread of 3.18 %; the release check on another MI355X of system B read 1.043 and 7.80 % ([benchmarks/README.md](../benchmarks/README.md)). On real prefill it is not met, at 1.21 to 1.22. The even layout of chapter 4 came after this measurement and shortens the heaviest tiles of 513- to 1,024-token calls; we did not measure max / mean again.

## Correctness: 350 rows, 0 fail, the same bits on both systems

An element of y passes when `|y - bf16(ref)| <= 2 ulp_bf16(ref) + 1e-3 rms(ref)`, against an fp64 PyTorch reference in which h is rounded to bf16. The reference rounds h because the kernel stores h as bf16 between its two phases by design, so the reference computes the same function.

A row of the correctness matrix gets one of three verdicts. PASS: no element is outside the tolerance, all launches of the row return the same bits, and the status is 0 with no retry. PASS(ties): the same, except that some elements are outside the tolerance and every one of them is a rounding tie of h at bf16. The kernel accumulates gate and up in fp32 and the reference in fp64, so an h within that error of the midpoint between two bf16 values can round the other way and move a few elements of its token. The check accepts a token only when at most four such neurons, each within 0.001 ulp of its midpoint, rounded the other way put every element of the token inside the unchanged tolerance (`explain_ties` in [benchmarks/correctness_matrix.py](../benchmarks/correctness_matrix.py)). FAIL is everything else.

| check | result |
|---|---|
| the correctness matrix ([benchmarks/correctness_matrix.py](../benchmarks/correctness_matrix.py)): 350 rows of shape, routing and grid, 10 or 20 launches each, grids 1, 2, 7, 64, 255, 256 and 257 | 238 PASS, 112 PASS(ties), 0 FAIL, for the default and for fast on both systems; every row repeats bit for bit |
| rows at the kernel's own grid, which the matrix does not exercise | 1,323 per system, then 2,124 on A and 2,485 on B with other seeds: 0 FAIL |
| the test suite | the last state of the kernel, on day 8 on system B: 5,584 passed, 111 skipped, 0 failed of 5,695 tests. The published tree, on day 9: the kernel's own suite read 5,566 passed, 118 skipped, 0 failed of 5,684 tests on system A, and the torch layer's tests 177 passed, 2 skipped on system B. [tests/kernel/README.md](../tests/kernel/README.md) has the skips: 8 tests that launch a deliberately broken build and 2 that start two processes are off by default, and 11 tests of the day-8 suite are not in the tree |
| output bits ([benchmarks/output_bits.py](../benchmarks/output_bits.py)): SHA-256 over 94 reference calls | default `405685edc9372bf9`, unchanged since day 4; fast `84c25d0805248bac`; each equal on A and B |

The rows are in [results/correctness.csv](../results/correctness.csv). Z-MoE returns the same bits from run to run; the baseline's atomic adds do not. On day 2, on the first system, Z-MoE's relative rms error against that reference was 1.65 to 1.67e-3 with 0 to 38 elements outside the tolerance. The baseline's was 3.8 to 4.1e-3 with 4.1 to 6.2 % of its elements outside, and 2.35e-3 with 1.4 to 2.6 % outside with its own epilogue that reduces without atomics, for 0 to 3 % more time. The tolerance is this repository's, with a reference that rounds h as Z-MoE does; it is not an acceptance criterion of FlyDSL.

Next to a second process, the case of the first limit above, a wrong output is what we looked for. After the fixes of day 4 we counted 0 wrong outputs in 350,000 MXFP4 and 218,000 bf16 launches next to the baseline. The control of that test, a build with one barrier left out, went from 5.3 wrong launches per 40,000 to 0.08 during day 6, so the test no longer shows that it would catch the race ([chapter 8](08-what-eight-days-taught-us.md) has what replaced it).

### The fast variant's tolerance, probed with one scaled channel

The fast variant is held to the same tolerance, `tolerance` in [zmoe/reference.py](../zmoe/reference.py), and this is what we measured. A slot is one 16-byte store of its partial outputs: 8 values that share one exponent, four adjacent output channels in each of two adjacent 16-column blocks ([chapter 3](03-the-kernel.md#the-fast-variant-half-size-partial-outputs-and-two-cut-levers)). Rows two to five are one probe without exponents: one of the 7,168 output channels is scaled by a power of two in every expert, and both builds run the same three calls. The calls are 64 tokens of real decode, 1,024 of real prefill and 2,048 uniform, in that order, on system A (the 64 times row: system B).

| weights | result |
|---|---|
| output channels of one scale inside a slot | the correctness matrix passes with the default's counts: 350 rows, 0 FAIL |
| one channel 8 times its slot neighbors, no exponents | 0, 38 and 34 elements outside the tolerance, where the default has 0, 36 and 35 |
| 16 times | 0, 9 and 6 (the default: 0, 7 and 0) |
| 32 times | 4, 58 and 85 (the default: 0, 1 and 4) |
| 64 times | 21, 252 and 497 (the default: 0, 6 and 0) |
| the pattern of DeepSeek-V3's last layer, with exponents | 369 of 370 calls pass (115 of 122 in earlier checks) |
| one channel 64 times the others or more, with exponents | 21 of 362 calls fail, by 1 to 5 elements |

We built the probe's weights; no layer has one output channel scaled by a power of two in every expert. On them the default itself leaves the tolerance, by counts that do not grow with the factor, and we have no cause for that. The tie check of the correctness matrix was not run on these calls. So read the table as the distance between the two builds. At 8 times they differ by one or two elements. At 32 times 57 of the fast variant's 58 elements and 81 of its 85 are outside only with the flag, all but one of them in the slot of the scaled channel. The 8 values of a slot share one exponent, so the neighbors of a large channel take its step.

We found the need for exponents late. q15 was as accurate as fp32 partial outputs on the weights of the correctness matrix, whose output channels are of one scale; the probe above came on day 7. Then we sampled 72 of the 14,848 experts of the public DeepSeek-V3 checkpoint ([results/real_weights.csv](../results/real_weights.csv)). Inside a slot the norms of a down projection stay within a factor of 4.45 in the layers sampled from 3 to 59. In the last layer 2 of the 12 sampled experts have slots at 16 or more, 5 and 4 of them, the widest at 22.0 and 29.0. The default build fails the rule too: once in the 873 calls of the last of these checks, by one element in a channel 128 times the others. The fast variant does not claim the default's tolerance on a layer like DeepSeek-V3's last. Real weights with real inputs were not run.

## Read next

- [4. Where the time goes](04-where-the-time-goes.md): why the losing points lose, in counted bytes and in the tail of the cut.
- [7. What did not work](07-what-did-not-work.md): what we tried on the points that still lose.
- [9. Reproduce](09-reproduce.md): the command behind each table and figure of this chapter.

---
<p align="right"><a href="05-using-it.md">&larr; previous</a> &nbsp;|&nbsp; <a href="README.md">Contents</a> &nbsp;|&nbsp; <a href="07-what-did-not-work.md">next &rarr;</a></p>
