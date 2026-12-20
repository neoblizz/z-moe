[Z-MoE](../README.md) / [Documentation](README.md) / 9. Reproducing the Results

# 9. Reproducing the Results

In this chapter we list the command behind every table and figure, say what the commands need, and report what we ran again from the published tree. Every figure in chapters 1 to 8 can be redrawn on a laptop from the stored data. For the points that we held again, the ratios lie within 0.03 of the ratios of record, and each has the same class (win, tie or loss) as in the record. The scripts are in [benchmarks/](../benchmarks/), the data are in [results/](../results/), and the scripts that draw the figures are in [docs/anim/](anim/).

Run all commands from the root of the repository. Days 9 and 10 were the release check, in which we ran the scripts and tests from the published tree. We ran the scripts on system B and the kernel's own suite on system A, and on day 10 we made a last pass of the checks below on system A. The benchmark scripts that changed after day 9 were run again on day 10, and [benchmarks/README.md](../benchmarks/README.md) says which ones. After these runs we cut the kernel source down, which also changed one line of the driver of the byte counts, and the sections [Checking the Published Kernel](#checking-the-published-kernel) and [Tests](#tests) say what we ran again from the tree as it is now. Systems A and B and held timing are defined in [1. The Problem](01-the-problem.md#terms-and-conventions) and in the [Glossary](glossary.md#measurement).

## What You Can Run Where

What can be run depends on the machine, and we distinguish three tiers. The first tier is a laptop without a GPU. It runs the fp64 reference ([zmoe/reference.py](../zmoe/reference.py)), the planner ([zmoe/plan.py](../zmoe/plan.py)), the algorithm in plain torch ([zmoe/sketch.py](../zmoe/sketch.py)), the four [examples](../examples/) and the CPU tests, and every figure can be redrawn there from the files in [results/](../results/). This tier needs `pip install -e ".[test,figures]"`, with a Pillow 10 that has raqm.

The second tier is one MI355X, which runs the kernel and the scripts in [benchmarks/](../benchmarks/README.md). The output-bits check takes 126 s and the correctness matrix 395 s. The balance stamps take 133 s at one point. Held timing takes 531 s for three points with the baseline, on a GPU with nothing else on it. The build check takes 60 s. It launches nothing and therefore needs FlyDSL but no GPU.

The third tier adds profilers. Byte counts with the hardware counters of rocprofv3 take 12 to 34 s per counter set and point (see [benchmarks/bytes/](../benchmarks/bytes/README.md)). Thread traces take 1 to 3 minutes per launch (see [benchmarks/trace/](../benchmarks/trace/README.md)).

## Requirements

The second and third tiers need the following components. The table gives the versions that we measured with.

| Component | Version | Tier |
|---|---|---|
| FlyDSL | 0.6.0 at commit `c9220c476479b87b2cfcd5fac37878896a23be17`, unmodified, as a source checkout on `PYTHONPATH` | 2, 3 |
| LLVM | llvm-project `e2ce52c885` with the eight patches of FlyDSL's `thirdparty/llvm-extensions`, built by FlyDSL's `scripts/build_llvm.sh`, without the patch in [compiler_patches/](../compiler_patches/README.md) | 2, 3 |
| ROCm | 7.2.0 | 2, 3 |
| PyTorch | 2.14.1+rocm7.2 | 2, 3 |
| rocprofv3 | 1.1.0 | 3 |
| rocprof-trace-decoder | 0.1.6, a download of its own (ROCm 7.2.0 does not ship it) | 3, traces |

All numbers of record were measured with the unpatched compiler. With either compiler, the build guard ([zmoe/kernel/checks/guard.py](../zmoe/kernel/checks/guard.py)) reads the final instructions of every build before its first launch and refuses a build that it flags.

## Commands for Tables and Figures

The following table lists the figures and tables in the chapters. For each of them it gives the stored data, the script or the column that reproduces it, and how such data are measured on a device. To redraw a figure, run its script, `python3 docs/anim/<script>.py`, which recomputes each number that it draws and stops if one differs. The tables in the chapters were typed from the columns of the data file that is named in the second column. `python3 results/summarize.py` counts the wins, ties and losses of chapter 6 again and lists the ratios that are not counted. The scripts in the last column are under `benchmarks/`.

| Figure or table | Data in `results/` | Script or column | Measurement on a device |
|---|---|---|---|
| Figure 1.1: the matrix units of both kernels over one call | `matrix_units.npz`, `matrix_units_summary.csv` | `bubbles.py` | `trace/capture.sh`, then `trace/matrix_units.py --npz` |
| Figure 1.2: six tiles under two schedules | none: the planner | `schedule.py` | no device |
| Figures 2.1 to 2.4, Figure 5.1 and the table of grids 6, 8, 12 and 256 | none: the planner | `words.py`, `cut.py`, `grid.py`, `cost_line.py` | no device |
| Figure 2.5 and the table of real calls: two decode calls as plans | `plans_decode.json` (the 16- and 64-token calls) | `real_plans.py` | `balance.py --point m16dec` for the stamps; the plan is the planner's |
| Figures 3.1 and 3.2: the passes of one wavefront, the 16-tick slots of one matrix unit | `passes_one_wavefront.csv`, `mfma_slots.csv` | `unit.py`, `matrix_slots.py` | `trace/capture.sh`; the cut into passes has no script here |
| Figure 3.3: slabs, flags and the sum | none: the planner | `reduce.py` | no device |
| Chapter 3, the fast variant over the default | `table_of_record.csv` | column `over_default_by_mean` | `held.py` |
| Chapter 3, the fast variant against channel scales | `real_weights.csv`, `correctness.csv` | none | `correctness_matrix.py --fast` for the first row; the probes have no script here |
| Figure 4.1 and the two tables of counted bytes | `bytes.csv` | `bytes.py` | `bytes/pmc.sh` with `drv.py`, `parse.py`, `need.py`, `table.py` |
| Figures 4.2 and 4.3: one expert's two tiles, the 256 launch ids of a call | `in_step_expert.csv`, `launch_timeline_m576.csv`, `bytes.csv` | `in_step.py`, `launch_timeline.py` | `balance.py` for the default; the arm before the even layout is not an option of it |
| Figure 4.4 and the table of the decode gap | `decode_account.csv` | `decode_account.py` | computed from `balance.py`, `bytes/` and `held.py`; the split has no script here |
| Figures 6.1 and 6.2, the five tables of points, the counts | `table_of_record.csv` | `reading.py`, `results.py`; `python3 results/summarize.py` | `held.py --baseline --aa`, with `--mode both` for the queued rows |
| Chapter 6, the best point and the worst | `table_of_record.csv`, `bytes.csv`, `balance.csv` | none | `held.py`, `bytes/`, `balance.py` |
| Figure 6.3 and the table of trace shares | `trace_calibration.csv` | `calibration.py` | `trace/capture.sh`, then `trace/matrix_units.py` for the busy share; the three calibration kernels are not published |
| Chapter 6, balance | `balance.csv` | none | `balance.py` |
| Chapter 6, correctness | `correctness.csv` | none | `correctness_matrix.py`, `output_bits.py` |
| Figure 7.1: time against grid size | `grid_sweep.csv` | `grid_sweep.py` | held timing at forced grids; `held.py` here holds the kernel's own grid only |
| Chapter 7, every dead end | `dead_ends.csv` | none | stated per row |
| Chapter 8, the days and the counts | `history.csv` | none | stated per row |

The table of real calls in chapter 2 gives tile counts over several routing draws, but only the two plans that are drawn there are stored.

## Checking the Published Kernel

We checked that the kernel in this tree compiles to the same instructions and returns the same output bits as the kernel that we measured. On day 9 we compiled the seven default builds and the same seven builds with `fast=True`, once from the published tree as it was then and once from the tree that we used to measure the numbers of record. All 70 final listings have the same md5 in both trees. After that check we cut the kernel source down and split it into modules, and on day 10 the commands below printed the same 70 md5 values and the same two hashes from the tree as it is now. The SHA-256 over 94 output tensors is `405685edc9372bf9` for the default build and `84c25d0805248bac` for the fast variant, which are the hashes of record. The md5 values hold for the pinned compiler. The hashes hold for the torch build listed above, because a torch generator draws the weights on the GPU.

```sh
python benchmarks/check_build.py; python benchmarks/check_build.py --fast
python benchmarks/output_bits.py; python benchmarks/output_bits.py --fast
```

## Cost of the Main Table

The table of record comes from six runs per system, which we made on day 8. By the runs' own clocks, each run took 5 to 12 minutes on one MI355X and the six runs of a system took 51 to 52 minutes in total. On day 10 we held three of its points again from this tree, together with the baseline:

```sh
python benchmarks/held.py --points showcase,m64dec,m1024real --baseline --aa
```

`held.py` holds every arm in one shared arena and prints the times, the A/A resolution of the run and the ratios. The key `showcase` names 4,096 tokens with balanced routing. The following table compares the ratios of this run with the ratios of record, by mean on system B.

| Point | Default, day 10 | Default, record | Fast, day 10 | Fast, record |
|---|---|---|---|---|
| showcase | 0.813 | 0.821 | 0.780 | 0.785 |
| m64dec | 1.112 | 1.097 | 1.062 | 1.056 |
| m1024real | 0.984 | 0.969 | 0.924 | 0.908 |

The six ratios lie within 0.017 of the ratios of record, and three of them are more than 0.01 away. Each has the same class as in the record. Both builds win in the first row of the table, lose in the second and win in the third. The run was one job, and it ran on a different MI355X of system B than the runs of record. Inside one run a mean resolves about 0.3 %.

In the last pass on system A, on day 10, we held `m64dec` alone. There the ratio of the default build was 1.130, against 1.102 of record. For the fast variant it was 1.077, against 1.052.

From this tree we did not run the other points of the table, the queued mode beyond one short check, a new thread trace, the fast variant through the correctness matrix, or the third counter set of the byte count. For these, the numbers in this repository are the ones that we measured on days 2 to 8.

## The Routing Trace

The points with real routing, the output-bits check and the correctness matrix read a routing trace, which is a file of expert ids without text or token ids. The path of the file comes from the environment variable `ZMOE_ROUTING_TRACE` or from the option `--trace`. [benchmarks/routing/README.md](../benchmarks/routing/README.md) describes what the file contains, how it was recorded and where it is.

## Tests

```sh
python3 -m pytest tests -q -m "not gpu"   # no GPU
python3 -m pytest tests -q                # on an MI355X
python3 -m pytest tests/kernel            # the kernel's own suite
```

The tests come in three sets, each with its own command. The first set needs no GPU and has 155 tests, which take about 20 s on our development machine. They check the planner on the two small plans from the documentation, the algorithm in plain torch against the fp64 reference at every grid, the MXFP4 codec, the torch module, the workload generators, the static checks on made-up listings and what the examples print.

On an MI355X the second command adds the device tests of the torch layer. On system B on day 9 it reported 177 passed and 2 skipped. The tree has one more test since then, and on day 10 the command reported 178 passed and 2 skipped on the same system.

The kernel's own suite runs only when you name it, as the third command does. On day 9 it had 5,684 tests, and we ran it on system A. There 5,566 tests passed, 118 were skipped and 0 failed. The run took about 45 minutes of test time with a warm compile cache. [tests/kernel/README.md](../tests/kernel/README.md) lists the skipped tests, and also the 11 tests of the day-8 suite that were not in the tree, 7 of which run the baseline as a second process. When we cut the kernel source down after that run, we also removed the tests of the switches that went out of the kernel, and the suite of this tree has 4,104 tests. On day 10 we ran a sample of 966 of them on system B. In this sample 957 tests passed, 9 were skipped and 0 failed. In a second job on the same day we ran `test_down_chain.py` whole and the six tests that we added after the cleanup, and none of them failed. Tests that launch a deliberately broken build, or two processes on one GPU, are switched off by default, because such a build can fault or hang a GPU that others share.

## See Also

- The [Glossary](glossary.md) defines the terms of the kernel, the device and the measurements.
- [6. Experiments](06-experiments.md) has the table that these commands measure, including every loss.

---
<p align="right"><a href="08-lessons-learned.md">&larr; previous</a> &nbsp;|&nbsp; <a href="README.md">Contents</a> &nbsp;|&nbsp; <a href="glossary.md">next &rarr;</a></p>
