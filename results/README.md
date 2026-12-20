# Results Data

This directory contains the data behind every figure, table and number in this repository. Each file was made
from one of our records. For every file, the table below lists what it contains, whether its content was measured or
computed, on which system and day, by which method, and where it is used. The figures are in [`docs/fig/`](../docs/fig),
and the scripts that draw them are in [`docs/anim/`](../docs/anim).

| File | Contents | Kind | System | Day | Method | Used in |
|---|---|---|---|---|---|---|
| `table_of_record.csv` | 140 rows, one per workload point, system, variant and mode: mean and median time, the baseline's, the ratio, the run's A/A, the margin, the class, the round means, the baseline's configuration | measured; margin and class computed | A, B | 8 | held timing, every arm of a point in one run | `results.png`, `reading.gif`; README, chapter 6 |
| `summarize.py` | the win, tie and loss counts from that table, and the ratios that are not counted | | | | | chapter 6 |
| `matrix_units.npz` | busy share of the matrix units of 32 traced compute units per bin of 25/3 µs, for Z-MoE and for the baseline's two kernels; start, span and instruction count per unit; a provenance string | computed from measured traces | B | 6 to 7 | thread trace of one launch per kernel | `bubbles.gif`; README, chapter 1 |
| `matrix_units_summary.csv` | per traced kernel: wavefronts, matrix instructions, busy share of the wall clock and of wavefront lifetime, spans | computed from the same traces | B | 6 to 7 | the same traces | chapters 1 and 6 |
| `passes_one_wavefront.csv` | one Z-MoE wavefront as 46 consecutive segments: launch, 8 gate and up passes, 14 down passes, the gaps between them, the flag and the reduction; in ticks | computed from the same traces | B | 6 to 7 | segments cut at the rows of the sweep loops | `matrix-slots.png`, `unit.gif`; chapter 3 |
| `mfma_slots.csv` | issue ticks of the matrix instructions of one matrix unit during a window of 3,456 ticks, for Z-MoE and for the baseline's first kernel | computed from the same traces | B | 6 to 7 | all wavefronts of that SIMD merged | `matrix-slots.png`; chapter 3 |
| `launch_timeline_m576.csv` | the 256 launch ids of a 576-token real prefill call, before and after the even layout: rank, tile, expert, rows, and the medians over 12 launches of start, end of gate and up, end of work, end of the flag wait, end | measured | B | 7 | a build that stamps its phases; both arms in one run | `launch-timeline.png`; chapter 4 |
| `in_step_expert.csv` | the two tiles of expert 1 (66 rows) of that call, before and after | measured | B | 7 | the same run | `in-step.gif`; chapter 4 |
| `even_layout.csv` | what the even layout changed at the 576-token real prefill call: bytes read from memory and read over needed, the held time after over before, the pairs of tiles of one expert and how many are in step, the share of the second weight stream that a pair in step keeps out of memory, the output bits | stated per row | A, B | 7 | stated per row | chapter 4 |
| `plans_decode.json` | the plans of a 16-token and a 64-token real decode call: rows and expert of every tile; XCD, rank and pieces of every launch id, with its end of work and end | plans computed by the planner on the host; times measured | B | 7 | a build that stamps its phases, medians over 12 launches | `real-plans.png`; chapter 2 |
| `bytes.csv` | bytes between the L2 and memory per call at 7 points, for the default, the default with half-size partial outputs and the baseline; the bytes a call needs by arithmetic; L2 hit rate; the held time of that day | counted bytes measured; needed bytes and parts computed | B | 7 | hardware counters at the L2, one input per point | `bytes.png`; chapter 4 |
| `decode_account.csv` | the gap to the baseline at 16-, 64- and 256-token decode, split into seven terms that add up to it | gap measured; terms computed | B | 7 | from stamps, counted bytes and held times | `decode-account.png`; chapter 4 |
| `grid_sweep.csv` | time against grid size at 8 points on B and 2 on A: the rule's grid, forced grids, one workgroup per unit, the baseline's two grids; one workgroup per tile at 3 decode points on B | measured | A, B | 7 | held timing, one run per point | `grid-sweep.png`; chapters 5 and 7 |
| `trace_calibration.csv` | what a thread trace shows (shares of EXEC, STALL, WAIT, IDLE) next to the busy share of the matrix unit, for three calibration kernels, the phases of Z-MoE and the baseline's two kernels | measured | B | 6 to 7 | traces taken with one recipe | `calibration.png`; chapters 6 and 8 |
| `balance.csv` | busy time per compute unit at 4 points: spread over the device, max over mean, shares of work, flag wait and reduction | measured | B | 6 to 7 | in-kernel stamps, 40 launches | chapter 6 |
| `real_weights.csv` | 72 experts in 16 layers of the public DeepSeek-V3 checkpoint: the spread of the output-channel norms inside groups of 8 adjacent channels, and inside the kernel's q15 slots | norms measured; spreads computed | no GPU | 7 | channel norms of the down projection | chapters 5 and 7 |
| `history.csv` | the kernel states by day and the counts against the baseline, each with its method, system and baseline configuration | measured | first, A, B | 2 to 8 | stated per row; the rows cannot be compared with one another | chapter 8 |
| `dead_ends.csv` | 22 dead ends, two of them about the measurement itself: the idea, what we expected, the result, the cause, whether we built it, and its configuration switch where the published kernel still has one | stated per row | not recorded per row | 2 to 8 | a ratio there is the new time over the old | chapter 7 |
| `correctness.csv` | the correctness matrix, the rows at the rule's own grid, the test suite, the output hashes, the error against the reference | measured | first, A, B | 2 to 8 | stated per row | chapters 6 and 9 |

## Conventions

We report a speed as the ratio of two times from one run, with the time of Z-MoE in the numerator. A ratio
of 0.814 means that Z-MoE took 0.814 of the baseline's time, and a value below 1 means that Z-MoE is faster.
The baseline is FlyDSL's two-stage MoE kernel `moe_2stage_a16wmix` at its best configuration for the point,
which the column `baseline_config` names.

These times are measured with a method that we call held timing. The arms of a point are the default build, the
fast variant, a second copy of the default and the baseline, and all of them are timed in one run, on one GPU
and in one shared memory arena. An arm is held, which means that it is called in a loop for 6 s, in 2 rounds,
over 8 routing draws in rotation. In mode `sync` the device is synchronized after every call. In mode
`queued` 58 calls are issued before the device is synchronized once, which is what a serving engine does.

A comparison is decided by the mean time. The 8 draws of a hold differ in work, so the median call belongs to one draw,
whereas the mean covers all of them. The tables give both values. On system B the method resolves about 0.3 % on a mean.

A/A is the ratio of the second copy of the default to the first copy in the same run. A ratio is a win or a loss when it
lies further from 1 than the margin, `max(0.01, 2 * abs(A/A - 1))`, and it is a tie otherwise.

Five holds of the runs of record are not counted. Their mean time was an artifact of the hold, and we report no time
and no ratio for them. In `table_of_record.csv` a row with such a hold has the class `not_counted`, and the column
`not_counted_hold` says whether the hold is the row's `own` or the `baseline`'s. That leaves six ratios of the table
without a value, and `summarize.py` lists them.

A and B are two systems of AMD Instinct MI355X, and no ratio mixes them. The entry "first" stands for the
system on which we started the work and worked until day 5. Days are counted from day 1, the first
day of the work, to day 8. Days 9 and 10 are the release check, in which we ran the scripts of
`benchmarks/` from the published tree (`benchmarks/README.md`). Those runs are checks, and their numbers
are not numbers of record.

The weights in every timing run are synthetic. Real routing is a replay of the expert ids that Qwen3-30B-A3B (128
experts, top 8) chose on coding-assistant sessions, with each of its experts split evenly over two of the 256
experts of the DeepSeek-V3 shape. It is not DeepSeek-V3's own routing.

A point is named by its token count and its routing. For example, `m64dec` is 64 tokens with real decode routing,
`m1024real` has real prefill routing, `m512uni` has uniform routing and `m256bal` has balanced routing, in which every
expert has the same number of rows. The point `showcase` is 4,096 tokens with balanced routing, and the chapters
call it 4,096 balanced tokens. Like every timing here, it runs at DeepSeek-V3's layer shape (256 experts, top 8,
hidden size 7168, intermediate size 2048, MXFP4 weights). Every expert receives exactly 128 rows at this point.
This workload is synthetic, and it is the best case for an equal cut. The 25 standard points have the value 1 in
the column `standard_point`, and `m2dec`, `m576real` and `m640real` are extra points.

Times are in microseconds (`us` in column names) and bytes are in MB of 10^6 bytes, except that
`passes_one_wavefront.csv` and `mfma_slots.csv` count clock ticks. A kernel state such as `zmoe-r14` names the kernel on
a given day, and `history.csv` lists the states.

A build that stamps its phases and a traced launch both show the structure of a call. Neither of them is a timing, and
the table above says which files were made from them.

## Recomputing the Counts

```
$ python3 results/summarize.py
Z-MoE's time over the baseline's, held timing by mean, standard points, synchronized
system  variant  wins  ties  losses  counted  not counted
A       default    15     1       7       23            2
A       fast       17     1       7       25            0
B       default    14     2       6       22            3
B       fast       17     1       6       24            1
ratios not counted: m1536real A default, m4096real A default, m1536real B default, m4096real B default, m1024bal B default, m1024bal B fast
win, tie and loss follow from the ratio and the margin in 134 of 134 counted rows
```

The script counts the values of the column `class`. For every counted row it also computes win, tie or loss again from
the ratio and the margin of the row, and its last line reports in how many rows the two agree.

## File Notes

In `table_of_record.csv` the ratio of the fast variant below 27 tokens repeats the default's within the A/A,
because the fast variant runs the default build there. At `showcase` on B the A/A by mean is 0.9893. In the
two rounds the second copy of the default read 2,176.9 and 2,176.7 µs, and the first copy read 2,200.0 and 2,200.6 µs.
The ratio of the fast variant to the default at that point is 0.9558 by mean and 0.9557 by median. At `m768real`
on A the table has one round of each hold. In a row of class `not_counted` the times of the hold that is not
counted and the row's ratio are empty, and the times of the other hold remain. Where the hold that is not
counted is the default's, the A/A of the run and the fast variant's ratio to the default are empty as well,
in both rows of the point. The margin is filled in every row.

In the column `baseline_config`, `B16` or `B32` is the baseline's tile height in rows. For its first kernel,
`tn` is the tile width, `kw` is the K split and `bnt1` is the cache policy of the weight loads, where 0 means
cached and 2 means non-temporal. For its second kernel, `tn2` and `bnt2` have the same meaning, `tk2` is the K
tile and `xcd2` is the XCD swizzle. An option that is not named keeps the baseline's own default. Where a point
has several candidates, the row is the one with the lowest mean in that run.

In `matrix_units.npz` the arrays `zmoe_busy`, `baseline_first_kernel_busy` and
`baseline_second_kernel_busy` have one row per traced compute unit and one column per bin, and the bins
are counted from the kernel's earliest wavefront start. A matrix instruction occupies its matrix unit for
16 clock ticks from its issue, and a value is the mean over the four matrix units of the compute unit.
The baseline keeps 1.96 and 3.91 wavefronts resident per SIMD in its two kernels. Its busy share of
wavefront lifetime, 28.69 % and 13.88 %, is therefore far below its busy share of the wall clock. The
wall-clock share is 56.15 % and 54.28 %, and kernels should be compared by it. In the summary,
`kernel_span_us_all_units` is the span over all 256 compute units and `traced_units_span_us` is the span
over the 32 traced ones.

`passes_one_wavefront.csv` and `mfma_slots.csv` are taken from shader engine 0, SIMD 0. Over all 128 traced wavefronts,
a gate and up pass takes 241,586 ticks on average and a down pass takes 70,822. The window of `mfma_slots.csv` is 3,456
ticks in both traces, which is room for 216 matrix instructions. Z-MoE issued 208 of them, and the
two wavefronts that share the SIMD in the baseline's first kernel issued 129. The column `issue_tick` counts from the
start of the window, which in the Z-MoE trace lies inside the third gate and up pass.

The middle variant of `bytes.csv`, `fast_partials_only`, is the default with half-size slabs (its partial outputs),
which is the fast variant as it stood on day 7. The count does not include the two changes to the cut
that today's fast variant adds. It dates from day 7, before the even layout became the default, and its times
are the held times of that day. At `m1024bal` the baseline's `call_us` and the three `time_over_baseline` cells
are empty, as in the table of record, because the baseline's hold at that point on system B is not counted.
The column `read_minus_needed_read_mb` is what a kernel read from memory beyond the bytes it needs by arithmetic.
For Z-MoE at `m576real`, `m1024bal` and `showcase` that is x and h fetched again by later passes, and for the
baseline a negative value is what its L2 saved.

In `launch_timeline_m576.csv`, launch ids 208 to 255 own no tile, so their `work_end_us` comes 1.1 to
2.5 µs after the start. Before the even layout their flag wait ends between 740 and 767 µs, while the last
worker ends at 1,006 µs. After it their flag wait ends between 681 and 743 µs, while the last worker ends at 979 µs.

The bytes and the pairs in `even_layout.csv` belong to one input, which has 29 second or third tiles.
The held ratios belong to 8 other routing draws, which have 14 to 27 such tiles and 23 on average,
so the two describe different calls.

The 3 rows of kind `forced_one_workgroup_per_tile` in `grid_sweep.csv` come from one run on system B at 16-, 64-
and 256-token decode, in which the grid of every draw is its tile count. The column `grid` holds the largest
grid of the 8 draws, and `note` holds the range. The ratios of these rows are relative to the kernel's own
grid (kind `rule`) held in the same run, and the mean of that hold is in `rule_grid_mean_us_same_run`. By
mean the ratios are 1.835 at 16 tokens and 1.067 at 64. At 256 tokens the kernel's own cut is already one
tile per workgroup for a draw of up to 256 tiles, which applies to 7 of the 8 draws. That row reads 1.072 by
mean and 1.014 by median. The columns `over_rule_grid_by_median`, `rule_grid_mean_us_same_run` and `note`
are new, and the first two are filled in every row.

The probe that took the sample in `real_weights.csv` grouped 8 adjacent channels, and the column
`largest_spread_in_a_slot` and the three columns `slots_at_least_8x`, `_16x` and `_32x` keep the probe's grouping.
A q15 slot of the kernel holds 8 output channels that share one exponent. They are four adjacent columns of the
even 16-column block of a pair and the same four columns of the odd block, so channels 0 to 3 and
16 to 19 are the first slot. The four columns with `kernel` in their names hold the same statistics for the kernel's
slots, computed from the same norms. With the kernel's slots the largest spread before the last layer is 4.45, and
with adjacent channels it is 4.30. In the last layer the largest spreads are 22.0 and 29.0 with either grouping,
and they occur in experts 128 and 255. These experts have 5 and 4 kernel slots with a spread of 16 or more,
and 3 and 5 groups of adjacent channels with such a spread.
