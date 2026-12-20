[Z-MoE](../README.md) / [Chapters](README.md) / 8. What eight days taught us

# 8. What eight days taught us about measuring a kernel

Against the baseline at its default configuration the kernel looked like a clear win on day 2. Against the baseline at its best it won 3 of 22 standard points on day 3, and at the last state it wins 15 of 23 on system A and 14 of 22 on system B. `TAG_VALUES` in [zmoe/kernel/zmoe.py](../zmoe/kernel/zmoe.py) holds the settings that rebuild the first complete kernel from today's source.

A ratio is a time over a time in one run, and below 1 is faster. [Chapter 1](01-the-problem.md#how-to-read-the-numbers) defines systems A and B, the first system, held timing and the holds that are not counted.

## The eight days in one table

| Day | What happened |
|---|---|
| 1 | Reading and design, nothing run. Two launches and a search for every cut, replaced the same day by one kernel in one launch. |
| 2 | First runs on the device. The kernel in four steps: one workgroup, any grid, 4-bit weights, tuning by trace. The measurement method corrected. |
| 3 | The baseline taken to its best configuration, and why it wins. Two faulting builds traced to one compiler defect. |
| 4 | Two races behind wrong results found and fixed, the defect located in LLVM's spiller. The first complete kernel, `zmoe-final`. |
| 5 | What the trace's stalls are, and the schedule that follows from it: `zmoe-r11`. We left the first system. |
| 6 | Eight experiments, five stopped by their own criteria. Synchronized decode at 1 to 4 tokens became wins: `zmoe-r13`, `zmoe-r13b`, `zmoe-r13c`. |
| 7 | The kernel at the baseline's grid sizes. The bytes of both kernels counted. Real weights against the q15 format. |
| 8 | The even layout of an expert's rows on by default, the fast variant behind one flag: `zmoe-r14`, `zmoe-r14b`. |

## The count against the baseline is not one curve

The next table counts wins, ties and losses over the standard workload points, as we read them on each day. Its rows differ in method, in system and in the baseline's configuration, so only the numbers inside one row compare.

| When | Wins / ties / losses | The baseline's configuration; method; system |
|---|---|---|
| Day 2 | 12 / 6 / 2 of 20 | default; one seed, one process; first system |
| Day 2, later | 6 / 3 / 13 of 22 | tuned caller arguments; rotated inputs, paired ratios per draw; first system |
| Day 3 | 3 / 2 / 17 of 22 | best, as in every row below; the same method |
| Day 4, the first complete kernel | 3 / 4 / 15 of 22 | the same method |
| Day 5, with the new schedule | 13 / 1 / 11 of 25 | held, by median; system A |
| Day 6, the same kernel | 11 / 5 / 9 (A), 11 / 3 / 11 (B) of 25 | held, by mean |
| Day 6, after the decode work at 1 to 4 tokens | 14 / 3 / 8 (A), 13 / 5 / 7 (B) of 25 | held, by mean |
| Day 8, the default build | 15 / 1 / 7 of 23 (A), 14 / 2 / 6 of 22 (B) | held, by mean, five holds not counted |
| Day 8, the fast variant | 17 / 1 / 7 of 25 (A), 17 / 1 / 6 of 24 (B) | the same |

## Seven beliefs that a measurement changed

### Two launches and a search were not needed

Our first design had two launches and a cost-weighted cut found by a prefix sum and a bisection. Its model charged every seam a partial write, an assumed constant, and predicted, by batch size, a mean of 0.91 to 1.00 of a tuned tile schedule's time (a model, nothing measured). We replaced it the same day: the layer is one sum and each neuron is a complete chain, so one kernel in one launch follows, and a [unit](glossary.md#the-kernels-objects) finds its [tile](glossary.md#the-kernels-objects) by divmod ([chapter 2](02-the-idea.md)).

### The wins did not survive a fair baseline

On day 2 we counted 12 wins against the baseline at its default configuration. Then we rotated the inputs and tuned two of the baseline's caller arguments that we had not tried. They gained it 3 to 16 %, a second pass found 2 to 10 % more, and the count fell to 3 wins. We found three causes on the first system. The cache of an XCD serves the baseline repeated expert weights: without it its call takes 1.14 of its time at 1,024 tokens of real routing. Its tiles keep two wavefronts on a SIMD (counted from its registers then; the traces of day 6 show 1.96 in its first kernel), and its granule is 1/8 to 1/28 of an expert pass. Most of the next five days went to these three.

### Green tests, wrong results

On day 3 every test passed. Next to a second process on the same GPU the kernel returned wrong y and reported no error. Above 256 tokens Z-MoE plans a call with FlyDSL's sorter, and the cause was a race in that sorter at the commit we pin, which shows only next to a second process on the same GPU; [zmoe/kernel/sorter.py](../zmoe/kernel/sorter.py) adds the one barrier it lacks. Below, 12 to 20 of 24,000 launches were wrong because a table in local memory was read without a barrier, and bf16 builds were a few ulp off in 45 % of launches. Two more builds faulted through one defect in LLVM's register allocator ([llvm/llvm-project#225054](https://github.com/llvm/llvm-project/issues/225054)). The source now states every barrier and wait, [zmoe/kernel/checks/guard.py](../zmoe/kernel/checks/guard.py) reads the final instructions of every build before its first launch, and an 81-line patch to one file of the spiller is in [compiler_patches/](../compiler_patches/).

### The stall color was not saturation

The trace of the first complete kernel drew 55 % of the work phase in its STALL color, and we read that as saturated matrix units with nothing to remove. On day 5 we counted matrix instructions: on the first system the units were busy 56 to 57 % of a wavefront's ticks, and [chapter 3](03-the-kernel.md) has the schedule that followed. Then we read the color as waste, which was wrong too: rule 8 below.

### An interleaved A/B overstated what a tick was worth

We expected 0.71 to 0.79 of a removed idle tick to come back as time, a figure from an interleaved A/B. Held in its own loop on day 5, on the first system, a removed tick returned 0.45 of itself. Every timing since is held ([chapter 6](06-experiments.md)).

### An idle workgroup is not capacity lost one for one

A workgroup that finishes early looked like wasted compute, so we planned to balance. In-kernel timestamps of system B changed that: a down pass at decode costs 1.25 to 1.40 µs per unit under full load against 0.77 to 0.83 µs in the empty tail. The workgroups share one memory stream, and those still at work run faster once the others have stopped ([chapter 4](04-where-the-time-goes.md)). [Chapter 7](07-what-did-not-work.md) has the four ideas that failed on it.

### The losses at prefill were bytes

Until day 7 we explained the remaining losses by schedules. Hardware counters on both kernels, read on system B, gave a shorter account: where Z-MoE lost at prefill it moved 7 to 10 % more bytes than the baseline, and at 576 tokens of real routing the excess was larger than the time gap. The even layout came from that count; with it the 576-token call reads fewer bytes than the baseline and still loses 2 to 3 %. [Chapter 4](04-where-the-time-goes.md) has the count and the decode gap that is not bytes.

## Eight rules for measuring a kernel

The rules that shaped the timing method are in [chapter 6](06-experiments.md), each with its incident: hold every arm, one arena, the baseline at its best, rotated inputs, both serving regimes, a build against itself for the resolution, the mean. These eight are the rest.

1. Time the harness. Every checked call was slow for two days, by 9 to 11 µs at 1 token, because the host read the status as two words where one read does. We found it on day 4, on the first system.
2. Do not read a profiled run as a timing. Computed on system B: runs under hardware counters put Z-MoE 5 to 10 % further behind the baseline than held runs do, and in the runs with in-kernel timestamps its call takes 3 to 8 % longer per byte than a held one.
3. Do not add instruction durations up to a time. In the traces of day 5 one sum of 4,336 ticks per K step left out 2.4 % of a wavefront's lifetime; the elapsed count was 4,420.
4. Calibrate a counter on a known stream. The byte count from the size field of rocprofv3 1.1.0 read half the true bytes in our runs.
5. Check that a positive control still fails. The control of our two-process test, a kernel without one barrier, was wrong 5.3 times per 40,000 launches in one state of the kernel and 0.08 times in a later one, so it is now a deterministic skew test.
6. Charge a change where it does nothing. On both systems one cut option of the fast variant first cost 0.03 to 0.26 % at the ten points where it changes no plan: 20 integer divisions, expanded into 1,426 scalar instructions, ran whether the cut applied or not.
7. Run a claim again with other seeds before keeping it. Several claims did not survive that; one was a win over the baseline claimed for 1-token decode on system A, which re-ran as a tie.
8. Calibrate the trace before reading its colors. A loop of nothing but matrix instructions keeps its unit busy 99 % of the time and is drawn 74 % STALL ([Figure 6.3](06-experiments.md)), so we report the idle share of the matrix units. It is 17 % of the work phase at 4,096 tokens with balanced routing, in which every expert gets exactly 128 rows: synthetic, and the best case for an equal cut.

Three times an artifact of the instrument looked like a result: 74 % STALL on a saturated loop, 0.974 to 0.978 by median for a build against itself, and the mean time of the five holds that are not counted ([chapter 6](06-experiments.md)).

## Read next

- [9. Reproduce](09-reproduce.md): the command behind every table and figure.
- [6. Experiments](06-experiments.md): the table at the last state, with every loss.

---
<p align="right"><a href="07-what-did-not-work.md">&larr; previous</a> &nbsp;|&nbsp; <a href="README.md">Contents</a> &nbsp;|&nbsp; <a href="09-reproduce.md">next &rarr;</a></p>
