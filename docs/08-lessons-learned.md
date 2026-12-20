[Z-MoE](../README.md) / [Documentation](README.md) / 8. Lessons Learned

# 8. Lessons Learned

In this chapter we look back at the eight days in which we built and measured the kernel. We give the timeline and the results as they stood on each day, then describe what we got wrong, and finally list the measurement practices that we adopted. On day 2 the kernel looked like a clear win over the baseline at its default configuration. On day 3 we compared it with the baseline at its best configuration, and it won 3 of 22 standard points. Against that configuration the current kernel wins 15 of 23 points on system A and 14 of 22 on system B. The first complete kernel can still be rebuilt from the current source with the settings that are stored in `TAG_VALUES` in [zmoe/kernel/config.py](../zmoe/kernel/config.py).

A ratio in this chapter is one time divided by another time from the same run, so a ratio below 1 means that the first time is the shorter one. Systems A and B, the first system, held timing and the holds that are not counted are defined in [1. The Problem](01-the-problem.md#terms-and-conventions).

## Timeline

| Day | Events |
|---|---|
| 1 | We spent the day on reading and design and did not run anything. The first design had two launches and a search for every cut, and we replaced it on the same day with one kernel in one launch. |
| 2 | We ran on the device for the first time, built the kernel in four steps (one workgroup, any grid, 4-bit weights, tuning by trace) and corrected the measurement method. |
| 3 | We took the baseline to its best configuration and found the reasons why it wins. We also traced two faulting builds to one compiler defect. |
| 4 | We found and fixed the two races behind the wrong results, and located the compiler defect in LLVM's spiller. The kernel of this day, `zmoe-final`, is the first complete kernel. |
| 5 | We found out what the stalls in the trace are and built the schedule that follows from this finding (`zmoe-r11`). On this day we also left the first system. |
| 6 | We ran eight experiments, and five of them were stopped by the criteria that we had set for them. With synchronized calls, the decode points at 1 to 4 tokens became wins (`zmoe-r13`, `zmoe-r13b`, `zmoe-r13c`). |
| 7 | We ran the kernel at the baseline's grid sizes, counted the bytes of both kernels and checked real weights against the q15 format. |
| 8 | We made the even layout of an expert's rows the default and put the fast variant behind one flag (`zmoe-r14`, `zmoe-r14b`). |

## Results over Time

The following table gives the wins, ties and losses over the standard workload points as we counted them on each day. The rows differ in the timing method, in the system and in the configuration of the baseline, so numbers can be compared only within one row.

| Day and kernel | Wins / ties / losses | Baseline configuration; method; system |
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

## What We Got Wrong

### Two Launches and a Search

Our first design used two launches and a cost-weighted cut, which it found with a prefix sum and a bisection. Its cost model charged every seam a partial write at a constant cost that we had assumed. Depending on the batch size, it predicted a mean time of 0.91 to 1.00 times that of a tuned tile schedule. This range is the prediction of a model, and we measured nothing for this design. We replaced the design on the same day, because the layer is one sum and each neuron is a complete chain. One kernel in one launch is therefore enough, and a [unit](glossary.md#kernel-objects) finds its [tile](glossary.md#kernel-objects) with a divmod (see [2. The Idea](02-the-idea.md)).

### An Untuned Baseline

On day 2 we counted 12 wins against the baseline at its default configuration. We then rotated the inputs and tuned two caller arguments of the baseline that we had not tried before. These two arguments were worth 3 to 16 % to the baseline, and a second tuning pass found another 2 to 10 %. After this tuning our count fell to 3 wins.

On the first system we found three reasons why the baseline wins at its best configuration. The first is that the cache of an XCD serves repeated expert weights to the baseline, and without that cache its call takes 1.14 times as long at 1,024 tokens of real routing. The second is that its tiles keep two wavefronts on a SIMD. At the time we counted this from its registers, and the traces of day 6 show 1.96 wavefronts in its first kernel. The third is its granule of work, which is 1/8 to 1/28 of an expert pass. We spent most of the following five days on these three properties.

### Passing Tests with Wrong Results

On day 3 every test passed, but when a second process ran on the same GPU the kernel returned a wrong y and reported no error. Above 256 tokens Z-MoE plans a call with FlyDSL's sorter, and there the cause was a race in the sorter at the commit we pin. This race appears only when a second process runs on the same GPU, and [zmoe/kernel/sorter.py](../zmoe/kernel/sorter.py) adds the one barrier that the sorter lacks. In smaller calls, 12 to 20 of 24,000 launches were wrong because a table in local memory was read without a barrier, and bf16 builds were a few ulp off in 45 % of launches.

Two more builds faulted because of one defect in LLVM's register allocator ([llvm/llvm-project#225054](https://github.com/llvm/llvm-project/issues/225054)). Every barrier and every wait is now written out in the source, and [zmoe/kernel/checks/guard.py](../zmoe/kernel/checks/guard.py) reads the final instructions of every build before its first launch. An 81-line patch to one file of the spiller is in [compiler_patches/](../compiler_patches/).

### Reading the Stall Color

The trace of the first complete kernel drew 55 % of the work phase in its STALL color. We took this to mean that the matrix units were saturated and that nothing was left to remove. On day 5 we counted matrix instructions instead, and found that on the first system the units were busy for 56 to 57 % of a wavefront's ticks. The schedule that followed from this count is described in [3. The Kernel](03-the-kernel.md). After that we read the STALL color as wasted time, which was also wrong, as practice 8 below explains.

### Interleaved A/B Timing

From an interleaved A/B comparison we expected that 0.71 to 0.79 of every idle tick that we removed would come back as time. On day 5, on the first system, we held each build in its own loop, and 0.45 of a removed tick came back. Every timing since then is held, as described in [6. Experiments](06-experiments.md).

### Idle Workgroups

A workgroup that finishes early looked like wasted compute to us, so we planned to balance the work. In-kernel timestamps from system B changed this view. At decode a down pass costs 1.25 to 1.40 µs per unit under full load and 0.77 to 0.83 µs in the empty tail. The workgroups share one memory stream, and those that are still at work run faster once the others have stopped (see [4. Where the Time Goes](04-where-the-time-goes.md)). The four ideas that failed for this reason are described in [7. What Did Not Work](07-what-did-not-work.md).

### Prefill Losses

Until day 7 we attributed the remaining losses to scheduling. We then read hardware counters for both kernels on system B, and they gave a shorter explanation. Where Z-MoE lost at prefill it moved 7 to 10 % more bytes than the baseline, and at 576 tokens of real routing the excess in bytes was larger than the gap in time. The even layout came out of this count. With it the 576-token call reads fewer bytes than the baseline but still loses by 2 to 3 %. The byte counts are in [4. Where the Time Goes](04-where-the-time-goes.md), which also covers the gap at decode that the bytes do not explain.

## Measurement Practices

The rules that shaped the timing method are listed in [6. Experiments](06-experiments.md), each with the incident behind it. Under these rules we hold every arm, give all arms one arena, run the baseline at its best configuration and rotate the inputs. We also time decode with synchronized and with queued calls, take the resolution of a run from the ratio of a build to its own copy, and decide by the mean. The remaining eight practices are listed below, each followed by the incident that led to it.

1. Time the harness as well as the kernel. For two days every checked call was 9 to 11 µs slower than necessary at 1 token, because the host read the status as two words where one read is enough. We found this on day 4, on the first system.
2. Do not read a profiled run as a timing. Runs under hardware counters put Z-MoE 5 to 10 % further behind the baseline than held runs do. In the runs with in-kernel timestamps its call takes 3 to 8 % longer per byte than a held call. We computed both figures from measurements on system B.
3. Do not add up instruction durations to obtain a time. In the traces of day 5 one such sum came to 4,336 ticks per K step, against an elapsed count of 4,420, and it left out 2.4 % of a wavefront's lifetime.
4. Calibrate a counter on a stream of known size. In our runs the byte count that we took from the size field of rocprofv3 1.1.0 was half of the true bytes.
5. Check that a positive control still fails. The control of our two-process test was a kernel without one barrier. It was wrong 5.3 times per 40,000 launches in one state of the kernel and 0.08 times in a later state, so the control is now a deterministic skew test.
6. Measure what a change costs at the points where it changes nothing. On both systems one cut option of the fast variant at first cost 0.03 to 0.26 % at the ten points where it changes no plan. The reason was that 20 integer divisions, expanded into 1,426 scalar instructions, ran whether the cut applied or not.
7. Run a claim again with other seeds before keeping it. Several of our claims did not survive this. One of them was a win over the baseline at 1-token decode on system A, which came out as a tie when we ran it again.
8. Calibrate the trace before reading its colors. A loop of nothing but matrix instructions keeps its matrix unit busy 99 % of the time, yet the trace draws 74 % of its ticks as STALL ([Figure 6.3](06-experiments.md)). We therefore report the idle share of the matrix units. This share is 17 % of the work phase at 4,096 tokens with balanced routing.

On three occasions an artifact of the measurement looked like a result. The first was the 74 % STALL share of a loop that keeps its matrix unit saturated. The second was a ratio of 0.974 to 0.978 by median for a build compared with itself. The third was the mean time of the five holds that are not counted (see [6. Experiments](06-experiments.md)).

## See Also

- [9. Reproducing the Results](09-reproduce.md) gives the command behind every table and figure.
- [6. Experiments](06-experiments.md) has the table for the last state of the kernel, including every loss.

---
<p align="right"><a href="07-what-did-not-work.md">&larr; previous</a> &nbsp;|&nbsp; <a href="README.md">Contents</a> &nbsp;|&nbsp; <a href="09-reproduce.md">next &rarr;</a></p>
