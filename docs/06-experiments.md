[Z-MoE](../README.md) / [Documentation](README.md) / 6. Experiments

# 6. Experiments

In this chapter we compare Z-MoE with the baseline at its best configuration. On system A the default build wins 15 of the 23 standard points that are counted, ties 1 and loses 7. On system B it wins 14, ties 2 and loses 6 of 22. The points that it loses are calls of 16 to 1,024 tokens. Each point is timed by the `held` loop in [benchmarks/held.py](../benchmarks/held.py), and every row of the timing tables in the Results section is in [results/table_of_record.csv](../results/table_of_record.csv).

Systems A and B, the first system, and what a traced launch or a stamped build can show are defined in [1. The Problem](01-the-problem.md#terms-and-conventions) and in the [Glossary](glossary.md#measurement). This chapter describes the timing method in full. The release check took place on days 9 and 10, when we ran the scripts and the tests from the published tree. The benchmark scripts that changed after day 9 were run again on day 10. After these runs we cut the kernel source down, and [9. Reproducing the Results](09-reproduce.md) says what we ran again from the tree as it is now.

## Setup

| Condition | Value |
|---|---|
| device | AMD Instinct MI355X: 256 compute units on 8 dies (XCDs), 4 matrix units per compute unit |
| systems | A and B. A number from days 1 to 5 that comes from the first system is marked as such |
| software | FlyDSL 0.6.0 at commit `c9220c476479b87b2cfcd5fac37878896a23be17`, unmodified; LLVM at `e2ce52c885` with the eight patches FlyDSL ships and without the patch in [compiler_patches/](../compiler_patches/); ROCm 7.2.0; PyTorch 2.14.1 built for ROCm 7.2; rocprofv3 1.1.0 and its trace decoder 0.1.6 for traces and byte counts |
| layer | DeepSeek-V3's shape: 256 experts, 8 per token, hidden width 7,168, intermediate width 2,048; MXFP4 weights, bf16 activations |
| weights | synthetic, drawn from seeds, in every timing run |
| routing | balanced (every expert the same number of rows), uniform, or real |
| workload points | named by token count and routing: `m64dec` is 64 tokens with real decode routing, `m1024real` is 1,024 tokens of real prefill, `uni` and `bal` stand for uniform and balanced routing; `showcase` is 4,096 tokens with balanced routing, a synthetic workload in which every expert gets exactly 128 rows and which is the best case for an equal cut |
| baseline | FlyDSL's two-stage MoE kernel `moe_2stage_a16wmix`: a sorter, a kernel for gate and up, and a kernel for down that adds into y with atomics |
| not reported | measurements of the device itself; this text gives times, bytes and thread traces of the two kernels |

What we call real routing is a replay of the expert ids that Qwen3-30B-A3B (128 experts, 8 per token) chose while it read long coding sessions. A prefill point replays consecutive tokens of user text and tool results, and a decode point replays tokens at assistant positions. The recorded file holds 1,070 assistant positions from six of its ten sessions, and every decode point draws from that pool ([benchmarks/routing/README.md](../benchmarks/routing/README.md)). Each source expert stands for two of the 256 experts of this layer, one of which is picked at random for every routed token. The skew of the routing is therefore that of a real model, but the routing is not DeepSeek-V3's own.

## Timing Method

We time a kernel by calling it back to back for 6 s and keeping the last 60 % of that time, and we call such a timing a hold. Every iteration of a hold reads the clock, calls the layer, synchronizes and reads the clock again. What we time is the whole call that a user issues. For Z-MoE this is one launch up to 256 tokens and two launches above that, and for the baseline it is the sorter and the two kernels. A queued hold issues 58 calls without checking them, then checks and synchronizes once, as a serving engine does, and divides the time by 58.

One run holds the default build, the fast variant, a second copy of the default build and the baseline at its best configuration. These arms are held one after the other on one GPU, in two rounds, and the order is rotated between the rounds. Each hold rotates through 8 routing draws on two sets of weights. A ratio is the mean time of a Z-MoE call divided by the mean time of a baseline call, so a ratio below 1 means that Z-MoE is faster. We form the ratio in each round and average over the rounds. The ratio between the two copies of the default build, A/A, shows what the run can resolve. We count a ratio as a win or a loss only when it is further from 1 than `max(0.01, 2 * |A/A - 1|)`, and as a tie otherwise.

On system B we can resolve a mean time to about 0.3 %. The level of a ratio against the baseline, however, moves by about 2 % with the routing draws.

## Results

The tables below have one row per workload point. Figure 6.1 shows how such a row is drawn as a dot.

<p align="center">
  <img src="fig/reading.gif" width="720" alt="Animation that builds a dot chart of the 25 standard points in four groups, for the default build on system A. It first shows the two times of one workload point as bars, then their ratio as one dot, then the gray tie band, and then the dots of all points. Each dot is the time of Z-MoE divided by the time of the baseline in the same run, on an axis from 0.75 to 1.15. Fifteen dots lie to the left of 1, one gray dot lies inside the gray tie band, and seven dots lie to the right of it. Two lines have no dot and carry the letters n.c. at their right end, because their ratios are not counted.">
  <br>
  <sub><b>Figure 6.1.</b> Time of Z-MoE relative to the baseline in the same run at the standard workload points, for the default build on system A. A dot to the left of 1 means that Z-MoE is faster, and a dot inside the gray band is a tie. A ratio that is not counted has no dot, and the letters n.c. stand at the right end of its line. Drawn by <a href="anim/reading.py"><code>docs/anim/reading.py</code></a>.</sub>
</p>

In each cell of the following tables the value for system A comes first and the value for system B second, separated by a vertical bar. All times are means per call. The letters W, T and L mark a win, a tie and a loss for Z-MoE, and a star marks a point outside the 25 standard ones. A cell contains the letters n.c. where a time or a ratio is not counted, and a paragraph below the tables names these cells. Below 27 tokens the fast variant runs the default build. The last of these tables repeats decode points with queued calls. The data are in [results/table_of_record.csv](../results/table_of_record.csv), which also has the medians, and `python3 results/summarize.py` recounts the wins, ties and losses from it.

| Real prefill | Default (µs) | Baseline (µs) | Default / baseline | Fast / baseline | Fast / default |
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

| Real decode | Default (µs) | Baseline (µs) | Default / baseline | Fast / baseline | Fast / default |
|---|---|---|---|---|---|
| m1dec | 61.5 \| 62.4 | 69.8 \| 69.9 | 0.881 W \| 0.894 W | 0.881 W \| 0.892 W | 1.000 \| 0.998 |
| m2dec* | 88.8 \| 90.4 | 91.6 \| 92.5 | 0.969 W \| 0.978 W | 0.969 W \| 0.978 W | 1.000 \| 1.000 |
| m4dec | 129.1 \| 130.6 | 134.9 \| 135.5 | 0.957 W \| 0.964 W | 0.957 W \| 0.963 W | 1.000 \| 0.999 |
| m16dec | 300.0 \| 302.7 | 285.9 \| 288.9 | 1.049 L \| 1.048 L | 1.050 L \| 1.048 L | 1.000 \| 1.000 |
| m64dec | 572.3 \| 576.9 | 519.4 \| 525.8 | 1.102 L \| 1.097 L | 1.052 L \| 1.056 L | 0.955 \| 0.962 |
| m256dec | 764.8 \| 776.8 | 779.5 \| 783.4 | 0.981 W \| 0.992 T | 0.958 W \| 0.968 W | 0.977 \| 0.976 |

| Uniform | Default (µs) | Baseline (µs) | Default / baseline | Fast / baseline | Fast / default |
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

| Balanced | Default (µs) | Baseline (µs) | Default / baseline | Fast / baseline | Fast / default |
|---|---|---|---|---|---|
| m256bal | 934.2 \| 948.9 | 903.7 \| 912.5 | 1.034 L \| 1.040 L | 1.027 L \| 1.032 L | 0.993 \| 0.993 |
| m1024bal | 1035.9 \| 1053.9 | 987.1 \| n.c. | 1.049 L \| n.c. | 1.016 L \| n.c. | 0.969 \| 0.968 |
| m2048bal | 1366.8 \| 1389.8 | 1571.6 \| 1590.9 | 0.870 W \| 0.874 W | 0.834 W \| 0.842 W | 0.958 \| 0.964 |
| showcase | 2197.9 \| 2200.3 | 2701.0 \| 2679.2 | 0.814 W \| 0.821 W | 0.774 W \| 0.785 W | 0.951 \| 0.956 |

| Queued | Default (µs) | Baseline (µs) | Default / baseline | Fast / baseline | Fast / default |
|---|---|---|---|---|---|
| m1dec | 41.4 \| 41.7 | 45.6 \| 44.8 | 0.907 W \| 0.929 W | 0.907 W \| 0.929 W | 1.0005 \| 1.0002 |
| m2dec* | 68.9 \| 69.4 | 67.6 \| 67.2 | 1.020 L \| 1.033 L | 1.019 L \| 1.033 L | 0.999 \| 1.000 |
| m4dec | 109.1 \| 109.9 | 112.0 \| 111.2 | 0.974 W \| 0.988 W | 0.975 W \| 0.989 W | 1.0005 \| 1.0005 |
| m16dec | 281.1 \| 282.2 | 266.4 \| 266.4 | 1.055 L \| 1.059 L | 1.055 L \| 1.059 L | 1.000 \| 1.000 |
| m64dec | 552.9 \| 555.5 | 496.9 \| 498.7 | 1.113 L \| 1.114 L | 1.063 L \| 1.071 L | 0.955 \| 0.962 |
| m256dec | 748.0 \| 755.4 | 759.5 \| 760.6 | 0.985 W \| 0.993 T | 0.960 W \| 0.968 W | 0.974 \| 0.975 |
| m1uni | 41.4 \| 41.7 | 45.7 \| 44.9 | 0.906 W \| 0.929 W | 0.906 W \| 0.929 W | 1.000 \| 1.000 |

We summarize the tables by batch size, for the default build on system A with synchronized calls. Z-MoE wins the standard prefill points from 512 tokens up, of which five are counted and two are not, and it wins decode at 1, 2 and 4 tokens. It loses in the middle of the range. The losses are decode at 16 and 64 tokens, uniform routing at 16, 256 and 512 tokens, and balanced routing at 256 and 1,024 tokens. All seven remain losses with the fast variant, although it brings 64-token decode from 1.102 to 1.052. A serving engine queues its decode calls, and with queued calls one more point becomes a loss. Decode at 2 tokens, which is a win with synchronized calls, is then a loss at 1.020 on A and 1.033 on B.

The counts in the following table are wins / ties / losses over the 25 standard points with synchronized calls.

| Build | System A | System B |
|---|---|---|
| default build | 15 / 1 / 7 of 23 | 14 / 2 / 6 of 22 |
| fast variant | 17 / 1 / 7 of 25 | 17 / 1 / 6 of 24 |

If we decided by the median instead of the mean, the default build would have 14 / 2 / 7 of 23 on A.

In five holds of the runs of record the mean time was an artifact of the hold and not a property of the kernel held. We report no time and no ratio for them. The test reads the round means of a hold and never a ratio, and it applies to the baseline's holds in the same way as to Z-MoE's. Four of the five are the holds of the default build at m1536real and at m4096real on both systems. At these two points the default build has no time and no ratio to the baseline, and the fast variant has no ratio to the default build. The fast variant's own holds at those two points are counted, and so are its ratios to the baseline. The fifth is the baseline's hold at m1024bal on system B, where neither build has a ratio to the baseline. This leaves six ratios to the baseline without a value. Two of them belong to the default build on A. On B, three belong to the default build and one to the fast variant. The counts of the default build are therefore out of 23 on A and out of 22 on B, and those of the fast variant are out of 25 and out of 24.

<p align="center">
  <img src="fig/results.png" width="720" alt="A dot chart of the 25 standard points in four groups, which are real prefill, real decode, uniform and balanced. The last row of the balanced group is the 4,096-token balanced call. The axis is the time of Z-MoE relative to the baseline, from 0.75 to 1.15, with a gray tie band around 1.00. The side to the left of the band is labeled Z-MoE faster, and the side to the right is labeled baseline faster. Every point has two lines, with circles for system A on the upper line and diamonds for system B on the lower line. Blue marks are the default build, green marks are the fast variant, and gray marks are ties. A ratio that is not counted has no mark, and the letters n.c. stand at the right end of its line. Below 27 tokens a line has one mark, because the fast variant runs the default build there. The legend gives the wins, ties and losses of both builds on both systems.">
  <br>
  <sub><b>Figure 6.2.</b> Time of Z-MoE relative to the baseline at the standard workload points, for the default build and the fast variant on both systems. A ratio that is not counted has no mark, and the letters n.c. stand at the right end of its line. Z-MoE is slower at 16- and 64-token decode, with uniform routing at 16, 256 and 512 tokens, and with balanced routing at 256 and 1,024 tokens. Drawn by <a href="anim/results.py"><code>docs/anim/results.py</code></a>.</sub>
</p>

## Notes on the Timing Method

The timing method above combines seven rules. For each rule, the following list gives an incident that illustrates it. The first five incidents happened on the first system.

- We hold every arm and never interleave the arms. On day 5 a build with one schedule change took 0.910 of the old time when the two builds were interleaved, and 0.934 to 0.937 when each was held.
- All arms share one arena, because on day 5 two instances of one build differed by as much as 1.9 % in separate arenas and by 0.05 % in a shared one.
- The baseline runs at its best configuration. On days 2 and 3 we found that two caller arguments that we had not tried were worth 3 to 16 % to the baseline. Our count fell from 12 wins on 20 points to 6 wins on 22 points, and then to 3 wins on 22.
- We rotate the inputs, because at 1 token a single repeated input hides a cache effect. On day 2 the baseline took 1.13 to 1.14 times as long on rotated inputs as on the repeated input, and Z-MoE took 1.07 times as long.
- We time decode with synchronized and with queued calls. On day 2, at 1 token, Z-MoE took 1.044 of the baseline's time with synchronized calls and 1.128 with queued calls.
- The ratio of a build to its own copy sets the resolution of a run. On day 8 on system B the copy of the default build took 0.989 of the default build's time at 4,096 balanced tokens in both rounds. A ratio in that row is therefore a win or a loss only when it is more than 2.1 % from 1.
- We decide by the mean, because the 8 draws of a hold differ in work. On day 6 a build compared with itself gave 0.974 to 0.978 by median and 0.998 to 0.999 by mean at m1024real.

The best configuration of the baseline follows a rule that depends on the token count. We found the rule by coordinate descent over the arguments of the baseline's caller, on 6 to 48 rotated draws per point. For each token count the rule names two to four candidates, among them the baseline's own defaults. Every run holds all candidates for each of its points, and the candidate that is fastest by mean is the one we compare against. In the runs of record the same candidate won on both systems. The column `baseline_config` of the table of record names it for every point, and the following table summarizes it.

| Argument of the baseline | Configuration in the runs of record |
|---|---|
| tile height | 16 up to 64 tokens, 32 from 512; at 256 tokens 32 with real routing and 16 with uniform or balanced |
| first kernel, tile width | 256 wherever the tile height is 32; 64 with a 4-way split of the reduction dimension at 16 and 64 tokens; the baseline's own choice elsewhere |
| second kernel | a tile width of 128 at 1 and 2 tokens, a reduction tile of 128 from 4 tokens, an XCD swizzle of 4 from 512 tokens |
| weight loads | set to non-temporal in both kernels at 1, 2 and 4 tokens and in the second kernel at 16; set to cached in both with real routing from 512 to 1,536 tokens and at 1,024 uniform tokens; the baseline's own choice elsewhere |

The search is a coordinate descent and is not exhaustive. The configurations for 8, 32 and 128 tokens were interpolated, and we have not shown that any of the configurations is optimal. At 1 token a check after the descent, on the first system, found that the tile width of the second kernel was worth another 1.6 % to the baseline, and the configuration in the runs of record includes it.

On one occasion two timing methods gave different answers. On day 5 we timed one build with both methods within one hour. On system A, held timing counted 11 wins, 1 tie and 10 losses on 22 points. On all 25 points it counted 13 wins, 1 tie and 11 losses. Our earlier method, which forms one ratio per rotated draw, counted 4 wins, 3 ties and 15 losses on the same 22 points. The two methods differ at seven points, and we did not examine why.

## Best and Worst Cases

For the default build the largest loss is 64-token decode with real routing, and the largest win on system A is the call of 4,096 balanced tokens. On system B the call of 2,048 uniform tokens is ahead of it, at 0.813 against 0.821. The following table lists the same quantities for the balanced point and for the decode point.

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

At 4,096 balanced tokens every expert receives exactly 128 rows, so the plan consists of 256 equal [tiles](glossary.md#kernel-objects) of 128 rows on 256 workgroups, one per compute unit. A stamped build shows the structure of this call on system B. The call spans 2,171.5 µs, and the median compute unit is busy for 1,923.2 µs of that span. Of the compute-unit time, 88.4 % is spent in work and 9.13 % in the reduction. The ratio at this point was 0.937 for the first complete kernel on day 4. That value was measured on the first system, so it is not comparable with the later ones. On day 5 the ratio was 0.821 on system A, and on day 6 it was 0.814 on A and 0.826 on B.

At 64 tokens, real routing produces about 145 tiles, and the grid rule does not align a call of 129 to 153 tiles. This is too many tiles for two workgroups per tile and too few to keep 256 workgroups busy with one tile each. A call of 146 tiles ([results/plans_decode.json](../results/plans_decode.json)) is cut into shares of 18 or 19 [units](glossary.md#kernel-objects), with 1.54 [pieces](glossary.md#kernel-objects) per workgroup, and the workgroups finish one after the other. They spend 9.23 % of the compute-unit time waiting for flags, whereas the workgroups of the 4,096-token balanced call spend 0.00 %. The bytes that the call moves are within 2.5 % of the baseline's. The fast variant recovers about half of the gap, but it changes the output bits, and we found no remedy that keeps them.

## Other Losses

The other losses also remain losses with the fast variant. With it, 16-token decode stays at 1.05 of the baseline's time. The ratio with uniform routing is 1.01 at 16 tokens, 1.04 at 256 tokens and 1.05 to 1.07 at 512 tokens. With balanced routing it is 1.03 at 256 tokens. At 1,024 balanced tokens it is 1.02 on system A and is not counted on system B.

We believe that the baseline wins these points because of the way it cuts the work. Its workgroups cut the outputs, namely the intermediate by neuron block in the first kernel and the output by column block in the second, and they combine the top-k with atomic adds. A finer grid therefore moves no extra data. At 64 tokens the baseline launches 9,216 workgroups for its first kernel and 8,064 for its second, whereas Z-MoE launches 256. These short workgroups keep every XCD streaming until the end of the call, and weights that are read repeatedly come from the cache of an XCD. Without that cache the baseline takes 1.14 of its time at 1,024 real tokens, 1.25 at 2,048 and 1.32 at 4,096, as we measured on day 3 on the first system.

A unit of Z-MoE carries all three products, so a boundary between units cuts the reduction dimension of the down projection, and every additional piece of a tile is one more full-width [slab](glossary.md#kernel-objects) that has to be stored and summed. Both effects are counted in [4. Where the Time Goes](04-where-the-time-goes.md), where they appear as the tail of the cut at decode and as 7 to 10 % more bytes at mid-size prefill before the even layout.

## Limitations

The numbers in this chapter are for one layer on a GPU that runs nothing else. The following five limitations come from the way the kernel is built and from what we did not run.

- The default build assumes that no other waiting kernel shares the GPU. Kernels that do not wait, such as attention, GEMMs or the baseline, only make a launch slower. A second Z-MoE launch, however, can occupy compute units with waiting reducers and starve the workers of the first launch. A flag wait then meets its deadline of 2.0 s, and the host relaunches the call or raises an error, but it never returns a partly written y. Two processes that run this layer on one GPU need to pass `share_n=2` to the module ([zmoe/nn.py](../zmoe/nn.py)). By construction, two launches that both use this setting do not meet the deadline, and we counted 0 deadlines in 39,677 launches of two processes.
- Every timing is of one layer called back to back with synthetic weights, and we have no end-to-end run of a model. We did not run real weights with real inputs. The only real weights that we read are 72 of the 14,848 experts of the public DeepSeek-V3 checkpoint, which we sampled to test the number format of the fast variant. On a layer like the last layer of that checkpoint, we do not claim the tolerance of the default build for the fast variant (see [the probe below](#tolerance-of-the-fast-variant)).
- The recorded routing comes from another model and is mapped onto the 256 experts of this layer, as described [above](#setup).
- The assumptions that the design makes about the device are listed in [3. The Kernel](03-the-kernel.md#assumptions-about-the-device). If the order in which launch ids start or the visibility of a flag store were different from what we assume, a user would see the same behavior as under the first limitation. A flag wait would meet its deadline, and the call would be relaunched or would raise an error, without a partly written y. The two assumptions about local memory are covered in the source by the waits and barriers that they require, and by a static check on the final instructions of a build ([zmoe/kernel/checks/](../zmoe/kernel/checks/)). Before they were covered, a launch next to another process could return a wrong y with status 0. The counts since the fixes are given under [Correctness](#correctness).
- We did not run other shapes at the last state of the kernel. On days 2 and 3, on the first system, a tensor-parallel shard and an expert-parallel split did not win at any of their points with real routing, and two other model shapes took 0.949 to 1.105 of the time of a baseline that was not yet at its best configuration. None of them was run again.

## Thread Traces

We traced Z-MoE and both kernels of the baseline at 4,096 balanced tokens on system B, within a few minutes of each other. A second parser reproduced every number below. The recipe for the traces is in [benchmarks/trace/](../benchmarks/trace/).

The traces show no idle gap. There are 0 holes on the 256 compute units, and on a traced compute unit the four wavefronts are outside the decoder's EXEC and STALL states at the same time for at most 2.05 µs. The traces also show that the STALL color covers 48 % of the work phase, and 44 % with the fast variant. On day 4 we had interpreted that color as saturation ([3. The Kernel](03-the-kernel.md#instruction-scheduling) describes what counting showed instead), and after day 5 we interpreted it as lost time. Three calibration kernels that we captured with the same recipe ([results/trace_calibration.csv](../results/trace_calibration.csv)) show that most of it is not lost time. The following table lists them next to Z-MoE.

| Kernel | Matrix unit busy | Drawn as EXEC / STALL |
|---|---|---|
| K1: nothing but back-to-back matrix instructions | 99.40 % | 25.53 / 73.97 % |
| K2: the K-step mix of the 4,096-token balanced call, operands hot | 93.37 % | 47.48 / 50.63 % |
| K3: the same mix with the weight stream | 93.02 % | 49.17 / 48.78 % |
| Z-MoE's sweeps at 4,096 balanced tokens | 94.13 % | STALL 47.00 % |
| Z-MoE's work phase: the sweeps and the time between passes | 82.86 %; idle 17.14 %, 5.17 points inside the sweeps and 11.98 between passes | 47.91 / 48.33 %, with 3.73 % WAIT and 0.02 % IDLE; 40.38 points of the STALL inside matrix instructions |
| the fast variant's work phase | idle 14.60 % | STALL 44.0 % |

<p align="center">
  <img src="fig/calibration.png" width="720" alt="A bar chart of the busy share of the matrix unit next to the share of ticks that a trace draws as STALL, for the three calibration kernels K1 to K3 and for the sweeps of Z-MoE. Calibration kernel K1, which contains nothing but matrix instructions, is 99.40 percent busy and is drawn 73.97 percent STALL.">
  <br>
  <sub><b>Figure 6.3.</b> Busy share of the matrix unit and share of ticks drawn as STALL, for three calibration kernels and for the sweeps of Z-MoE (thread traces on system B, captured with the same recipe). A loop of nothing but matrix instructions is drawn 74 % STALL, and the sweeps of Z-MoE show no more STALL than a calibration kernel with the same instruction mix. Drawn by <a href="anim/calibration.py"><code>docs/anim/calibration.py</code></a>.</sub>
</p>

A wavefront that keeps its matrix unit saturated is drawn as STALL whenever it has nothing else to issue during the 16 ticks for which a matrix instruction holds the unit. Of the 48 points of STALL, 40 are cycles of this kind. Scalar filler instructions would turn them into EXEC in the trace without gaining a tick, and we did not add any.

Lost time is the idle share of the matrix units. For Z-MoE this share is 17 % of the ticks of the work phase, of which 5 points lie inside the sweeps and 12 between passes, most of the latter in the stores to the slab. For the fast variant the idle share is 15 %. Over the whole call a matrix unit of Z-MoE is busy for 75 % of the time, and a matrix unit of the baseline for 56 % in its first kernel and 54 % in its second. These are shares of wall-clock time, averaged over 32 traced compute units ([results/matrix_units_summary.csv](../results/matrix_units_summary.csv)).

Our goal was a trace with no idle gaps and no stalls outside the reduction. The first half of this goal is met, but the second half is not, whether we take a stall to mean the STALL color or an idle matrix unit.

## Load Balance

We measure load balance as the busy time per compute unit, which we take from a stamped build. The numbers in the following table are from system B, for the kernel of day 6 at the kernel's own grid ([results/balance.csv](../results/balance.csv)).

| Point | Device-wide spread, (max - min) / median | Max / mean | Flag wait, % of compute-unit time |
|---|---|---|---|
| showcase | 3.18 % | 1.018 | 0.00 |
| m1536real | 51.8 % | 1.212 | 6.30 |
| m3072real | 53.7 % | 1.218 | 5.18 |
| m64dec | 20.1 % | 1.101 | 9.23 |

Our goal was for the busy times to be equal within a few percent. At 4,096 balanced tokens the measurement of record meets this goal, with a max / mean of 1.018 and a spread of 3.18 %. The release check, which ran on another MI355X of system B, measured 1.043 and 7.80 % ([benchmarks/README.md](../benchmarks/README.md)). On real prefill the goal is not met, with a max / mean of 1.21 to 1.22. The even layout of chapter 4 was added after this measurement, and it shortens the heaviest tiles of calls of 513 to 1,024 tokens. We did not measure max / mean again with it.

## Correctness

An element of y passes when `|y - bf16(ref)| <= 2 ulp_bf16(ref) + 1e-3 rms(ref)`, where ref is an fp64 reference in PyTorch in which h is rounded to bf16. The reference rounds h because the kernel, by design, stores h as bf16 between its two phases, so that the reference computes the same function as the kernel.

A row of the correctness matrix receives one of three verdicts. The verdict is PASS when no element is outside the tolerance, all launches of the row return the same bits, and the status is 0 without a retry. The verdict is PASS(ties) when the same holds, except that some elements are outside the tolerance and every one of them is a rounding tie of h at bf16. Such ties occur because the kernel accumulates gate and up in fp32 and the reference accumulates them in fp64. An h that lies within that error of the midpoint between two bf16 values can therefore round the other way and move a few elements of its token. The check accepts a token only when at most four such neurons, each within 0.001 ulp of its midpoint, put every element of the token inside the unchanged tolerance once they are rounded the other way (`explain_ties` in [benchmarks/correctness_matrix.py](../benchmarks/correctness_matrix.py)). Every other row is a FAIL.

| Check | Result |
|---|---|
| the correctness matrix ([benchmarks/correctness_matrix.py](../benchmarks/correctness_matrix.py)): 350 rows of shape, routing and grid, 10 or 20 launches each, grids 1, 2, 7, 64, 255, 256 and 257 | 238 PASS, 112 PASS(ties), 0 FAIL, for the default and for fast on both systems; every row repeats bit for bit |
| rows at the kernel's own grid, which the matrix does not exercise | 1,323 per system, then 2,124 on A and 2,485 on B with other seeds: 0 FAIL |
| the test suite | the last state of the kernel, on day 8 on system B: 5,584 passed, 111 skipped, 0 failed of 5,695 tests. The published tree, on day 9: the kernel's own suite read 5,566 passed, 118 skipped, 0 failed of 5,684 tests on system A, and the torch layer's tests 177 passed, 2 skipped on system B. [tests/kernel/README.md](../tests/kernel/README.md) has the skips: 8 tests that launch a deliberately broken build and 2 that start two processes are off by default, and 11 tests of the day-8 suite were not in the tree. After the kernel source was cut down and the tests of the removed switches were taken out, the kernel's own suite has 4,104 tests. On day 10 on system B a sample of 966 of them read 957 passed, 9 skipped, 0 failed, and the torch layer's tests 178 passed, 2 skipped. A second job ran `test_down_chain.py` whole and the six tests added after the cleanup, with 0 failed |
| output bits ([benchmarks/output_bits.py](../benchmarks/output_bits.py)): SHA-256 over 94 reference calls | default `405685edc9372bf9`, unchanged since day 4; fast `84c25d0805248bac`; each equal on A and B |

The rows are in [results/correctness.csv](../results/correctness.csv). Z-MoE returns the same bits from run to run, which the baseline with its atomic adds does not. On day 2, on the first system, we measured the relative rms error of Z-MoE and of the baseline against that reference, and the following table gives the results. Its last row is the baseline with its own epilogue, which reduces without atomics and takes 0 to 3 % more time.

| Kernel | Relative rms error | Elements outside the tolerance |
|---|---|---|
| Z-MoE | 1.65 to 1.67e-3 | 0 to 38 elements |
| the baseline | 3.8 to 4.1e-3 | 4.1 to 6.2 % of its elements |
| the baseline with its own epilogue | 2.35e-3 | 1.4 to 2.6 % of its elements |

This tolerance is our own, with a reference that rounds h as Z-MoE does, and it is not an acceptance criterion of FlyDSL.

We also looked for wrong outputs next to a second process, which is the situation of the first limitation above. After the fixes of day 4 we counted 0 wrong outputs in 350,000 MXFP4 launches and 218,000 bf16 launches next to the baseline. The control of that test is a build with one barrier left out. During day 6 the control went from 5.3 wrong launches per 40,000 to 0.08, so the test no longer shows that it would catch the race ([8. Lessons Learned](08-lessons-learned.md) describes what replaced it).

### Tolerance of the Fast Variant

The fast variant is held to the same tolerance, which is `tolerance` in [zmoe/reference.py](../zmoe/reference.py), and this section reports what we measured against it. A slot is one 16-byte store of the partial outputs of the fast variant. It holds 8 values that share one exponent, namely four adjacent output channels in each of two adjacent 16-column blocks ([3. The Kernel](03-the-kernel.md#the-fast-variant)). Rows two to five of the following table come from one probe without exponents, in which one of the 7,168 output channels is scaled by a power of two in every expert and both builds run the same three calls. The calls are 64 tokens of real decode, 1,024 tokens of real prefill and 2,048 uniform tokens, in that order. They ran on system A, except for the row with a factor of 64, which ran on system B.

| Weights | Result |
|---|---|
| output channels of one scale inside a slot | the correctness matrix passes with the default's counts: 350 rows, 0 FAIL |
| one channel 8 times its slot neighbors, no exponents | 0, 38 and 34 elements outside the tolerance, where the default has 0, 36 and 35 |
| 16 times | 0, 9 and 6 (the default: 0, 7 and 0) |
| 32 times | 4, 58 and 85 (the default: 0, 1 and 4) |
| 64 times | 21, 252 and 497 (the default: 0, 6 and 0) |
| the pattern of DeepSeek-V3's last layer, with exponents | 369 of 370 calls pass (115 of 122 in earlier checks) |
| one channel 64 times the others or more, with exponents | 21 of 362 calls fail, by 1 to 5 elements |

We constructed the weights of the probe ourselves, and no layer has one output channel that is scaled by a power of two in every expert. On these weights the default build itself leaves the tolerance, by counts that do not grow with the factor, and we do not know the cause. The tie check of the correctness matrix was not run on these calls. The table should therefore be read as the distance between the two builds. At a factor of 8 they differ by one or two elements. At a factor of 32 it is only with the flag that 57 of the 58 elements of the fast variant and 81 of its 85 are outside the tolerance. All but one of them are in the slot of the scaled channel. The 8 values of a slot share one exponent, so the neighbors of a large channel are stored with its step.

We found out late that the fast variant needs exponents. On the weights of the correctness matrix, whose output channels are of one scale, q15 was as accurate as fp32 partial outputs, and we ran the probe above only on day 7. After the probe we sampled 72 of the 14,848 experts of the public DeepSeek-V3 checkpoint ([results/real_weights.csv](../results/real_weights.csv)). In the layers that we sampled from 3 to 59, the norms of a down projection inside a slot stay within a factor of 4.45. In the last layer, 2 of the 12 sampled experts have slots with a factor of 16 or more. One of them has 5 such slots and the other has 4, and their widest slots are at 22.0 and 29.0. The default build also fails the rule, once in the 873 calls of the last of these checks, by one element in a channel that is 128 times the others. For the fast variant we do not claim the default's tolerance on a layer like the last layer of DeepSeek-V3. We did not run real weights with real inputs.

## See Also

- [4. Where the Time Goes](04-where-the-time-goes.md) explains the losses in terms of counted bytes and the tail of the cut.
- [7. What Did Not Work](07-what-did-not-work.md) describes what we tried on the points that still lose.
- [9. Reproducing the Results](09-reproduce.md) gives the command behind each table and figure of this chapter.

---
<p align="right"><a href="05-using-it.md">&larr; previous</a> &nbsp;|&nbsp; <a href="README.md">Contents</a> &nbsp;|&nbsp; <a href="07-what-did-not-work.md">next &rarr;</a></p>
