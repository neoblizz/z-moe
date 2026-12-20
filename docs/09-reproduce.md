[Z-MoE](../README.md) / [Chapters](README.md) / 9. Reproduce

# 9. Reproducing every table and figure

Every figure of chapters 1 to 8 redraws on a laptop from stored data, and the points we held again from the published tree lie within 0.03 of the record, each in the class it has there. The scripts are in [benchmarks/](../benchmarks/), the data in [results/](../results/) and the figure builders in [docs/anim/](anim/).

Commands run from the root of the repository. Days 9 and 10 are the release check, when we ran the scripts and tests from the published tree: the scripts on system B, the kernel's own suite on system A, and on day 10 a last pass of the checks below on system A. The benchmark scripts that changed after day 9 ran again on day 10 ([benchmarks/README.md](../benchmarks/README.md) says which). Systems A and B and held timing are defined in [chapter 1](01-the-problem.md#how-to-read-the-numbers) and the [glossary](glossary.md#measuring).

## Three tiers: a laptop, one MI355X, profilers

A laptop without a GPU runs the fp64 reference ([zmoe/reference.py](../zmoe/reference.py)), the planner ([zmoe/plan.py](../zmoe/plan.py)), the algorithm in plain torch ([zmoe/sketch.py](../zmoe/sketch.py)), the four [examples](../examples/) and the CPU tests. Every figure redraws there from the files in [results/](../results/). It needs `pip install -e ".[test,figures]"`, with a Pillow 10 that has raqm.

One MI355X runs the kernel and the scripts of [benchmarks/](../benchmarks/README.md): the output bits (126 s), the correctness matrix (395 s), the balance stamps (133 s at one point) and held timing (531 s for three points with the baseline, on a GPU with nothing else on it). The build check launches nothing, so it needs FlyDSL and no GPU (60 s).

The third tier adds profilers: byte counts with the hardware counters of rocprofv3 (12 to 34 s per counter set and point; [benchmarks/bytes/](../benchmarks/bytes/README.md)) and thread traces (1 to 3 minutes a launch; [benchmarks/trace/](../benchmarks/trace/README.md)).

## What the device tiers need

| Component | Version we measured with | Tier |
|---|---|---|
| FlyDSL | 0.6.0 at commit `c9220c476479b87b2cfcd5fac37878896a23be17`, unmodified, as a source checkout on `PYTHONPATH` | 2, 3 |
| LLVM | llvm-project `e2ce52c885` with the eight patches of FlyDSL's `thirdparty/llvm-extensions`, built by FlyDSL's `scripts/build_llvm.sh`, without the patch in [compiler_patches/](../compiler_patches/README.md) | 2, 3 |
| ROCm | 7.2.0 | 2, 3 |
| PyTorch | 2.14.1+rocm7.2 | 2, 3 |
| rocprofv3 | 1.1.0 | 3 |
| rocprof-trace-decoder | 0.1.6, a download of its own (ROCm 7.2.0 does not ship it) | 3, traces |

Every number of record was measured with the unpatched compiler. With either compiler the build guard ([zmoe/kernel/checks/guard.py](../zmoe/kernel/checks/guard.py)) reads the final instructions of every build before its first launch and refuses a build it flags.

## The command behind every table and figure

A figure script is `python3 docs/anim/<script>.py`; it recomputes each number it draws and stops on a difference. The tables of the chapters are typed from the columns of the file named; `python3 results/summarize.py` counts the wins, ties and losses of chapter 6 again and lists the ratios that are not counted. The last column names what measures such data on a device, under `benchmarks/`.

| Figure or table | Data in `results/` | Redraw or reprint | Measured on a device by |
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

Chapter 2's table of real calls gives tile counts over several routing draws; only the two drawn plans are stored.

## The published kernel is the measured one

On day 9 we compiled the seven default builds and the same seven with `fast=True` from this tree and from the tree the numbers of record were measured with: all 70 final listings have the same md5. The SHA-256 over 94 output tensors is `405685edc9372bf9` for the default and `84c25d0805248bac` for the fast variant, the hashes of record. The md5 values hold for the pinned compiler and the hashes for the torch build above, because a torch generator draws the weights on the GPU.

```sh
python benchmarks/check_build.py; python benchmarks/check_build.py --fast
python benchmarks/output_bits.py; python benchmarks/output_bits.py --fast
```

## What the table of record costs, and what we did not repeat

The table of record is six runs per system on day 8, each 5 to 12 minutes on one MI355X and 51 to 52 minutes per system in sum (by the runs' own clocks). On day 10 we held three of its points again from this tree, with the baseline:

```sh
python benchmarks/held.py --points showcase,m64dec,m1024real --baseline --aa
```

`held.py` holds every arm in one shared arena and prints the times, the A/A resolution of the run and the ratios. The key `showcase` names 4,096 tokens with balanced routing, in which every expert gets exactly 128 rows: synthetic, and the best case for an equal cut.

| Point, system B, by mean | Default, day 10 | Of record | Fast, day 10 | Of record |
|---|---|---|---|---|
| showcase | 0.813 | 0.821 | 0.780 | 0.785 |
| m64dec | 1.112 | 1.097 | 1.062 | 1.056 |
| m1024real | 0.984 | 0.969 | 0.924 | 0.908 |

The six ratios lie within 0.017 of the record, three of them more than 0.01 away, and each has the class it has there: two wins, two losses, two wins. The run was one job on another MI355X of system B than the runs of record; inside one run a mean resolves about 0.3 %. On system A the last pass of day 10 held `m64dec` alone: 1.130 for the default and 1.077 for the fast variant, against 1.102 and 1.052 of record. We did not run the rest from this tree: the other points of the table, the queued mode beyond one short check, a new thread trace, the fast variant through the correctness matrix, the third counter set of the byte count. For those, the numbers of this repository are the measurements of days 2 to 8.

## The routing trace

The points with real routing, the output-bits check and the correctness matrix read a routing trace: a file of expert ids, without text or token ids. Its path comes from the environment variable `ZMOE_ROUTING_TRACE` or from `--trace`. [benchmarks/routing/README.md](../benchmarks/routing/README.md) says what the file is, how it was recorded and where the file is.

## Tests

```sh
python3 -m pytest tests -q -m "not gpu"   # no GPU
python3 -m pytest tests -q                # on an MI355X
python3 -m pytest tests/kernel            # the kernel's own suite
```

The tests come in three tiers, one command each. The first needs no GPU: 154 tests in about 20 s on our development machine. They check the planner on the two small plans of the documentation, the algorithm in plain torch against the fp64 reference at every grid, the MXFP4 codec, the torch module, the workload generators, the static checks on made-up listings and what the examples print.

On an MI355X the second command adds the torch layer's device tests: 177 passed, 2 skipped on system B on day 9.

The kernel's own suite runs only when you name it, as the third command does. It has 5,684 tests: on day 9 on system A 5,566 passed, 118 skipped and 0 failed, in about 45 minutes of test time with a warm compile cache. The skips are listed in [tests/kernel/README.md](../tests/kernel/README.md), with the 11 tests of the day-8 suite that are not in the tree, 7 of which run the baseline as a second process. Tests that launch a deliberately broken build, or two processes on one GPU, are switched off by default: such a build can fault or hang a GPU that others share.

## Read next

- [Glossary](glossary.md): the words of the kernel, the device and the measurements.
- [6. Experiments](06-experiments.md): the table these commands measure, with every loss.

---
<p align="right"><a href="08-what-eight-days-taught-us.md">&larr; previous</a> &nbsp;|&nbsp; <a href="README.md">Contents</a> &nbsp;|&nbsp; <a href="glossary.md">next &rarr;</a></p>
