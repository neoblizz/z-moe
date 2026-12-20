# Kernel Tests

This directory contains the tests that the kernel was developed with, except the tests of experiments whose
switches are no longer in the kernel. There are 4,104 tests in 39 files. They launch the kernel, so they need an AMD
Instinct MI355X and FlyDSL, as docs/05-using-it.md describes. The tests of the torch layer, which run on any
machine, are one directory up.

Most tests compare the output of the kernel with the fp64 reference of `zmoe.reference` or
with the bits of another build. The other tests check a plan on the device against its host mirror word for word,
or they read the final ISA of a build.

## Running

```sh
python -m pytest tests/kernel                              # every file; controls and two-process tests are skipped
python -m pytest tests/kernel/test_op.py                   # one file
python -m pytest tests/kernel/test_any_grid.py -k small    # the small shapes of one file
python tests/kernel/goal_matrix.py --shapes small          # the correctness matrix as a script
```

A run needs the following:

| Need | Detail |
|---|---|
| the routing trace | Tests with replayed routing (`"replay:prefill"`, `"replay:decode"`) read expert ids that were recorded from Qwen3-30B-A3B. Set `ZMOE_ROUTING_TRACE` to the trace file (`benchmarks/routing/README.md` describes it). Without it those tests fail with a `FileNotFoundError` that names the variable. 25 of the files have such tests |
| a GPU of its own | A session takes a lock on its GPU, and a second session refuses to start (`support/session.py`). Two default builds in two processes on one GPU meet flag-wait deadlines |
| memory | One set of DeepSeek-V3 weights in MXFP4 takes 26.6 GiB on the GPU and its packed copy 5.6 GiB more by our computation, and several files hold two sets. torch reports 287 GiB on an MI355X. The check below ran the files in 12 processes |
| time | A build is compiled when a test first uses it, and FlyDSL keeps it in its cache (`FLYDSL_RUNTIME_CACHE_DIR`). On system A on day 9 the 45 files that the directory had then took 45 minutes of test time in 12 processes, 94 to 389 s each. The cache held the builds, and of its 3,681 files 18 were written during the check. A DeepSeek-V3 build that is not in the cache compiled in 6 to 30 s there. The files `test_lds_waits.py` and `test_column_frontier.py` compile 31 builds without the cache, each in a fresh process, in 370 s |

The exception is `test_compiler_patch.py`, which needs `llc` and `FileCheck` of an LLVM build and no GPU.

## Markers

| Marker | Meaning | Run by default |
|---|---|---|
| `gpu` | the test needs the kernel; where `zmoe.kernel_available()` is false the file is reported as skipped | yes, on the device |
| `controls` | the test launches a build with a barrier, a wait or a check left out on purpose | no: give `--controls` |
| `two_process` | the test starts a second process on the GPU of the run | no: give `--two-process` |
| `pins_default(field, ...)` | the test asserts the default value of these `ZMoeConfig` fields | yes; skipped when `ZMOE_LEVERS` forces one of them |

The directory has 8 controls, some of which show that a test can fail. In these controls the build without a
barrier gives a wrong result under the delay that the build with the barrier survives. The other controls show
that a barrier or a wait changes no bit on an idle GPU. The build of a control can fault or hang a GPU, and with it
the work of everybody else on that GPU.

The 2 two-process tests run two Z-MoE processes on one GPU, one test with the build for a shared GPU and
the other with the default build. The default build then meets flag-wait deadlines, and both processes
hold the GPU for minutes.

Run either kind only on a GPU that nobody else uses:

```sh
python -m pytest tests/kernel --controls -m controls
python -m pytest tests/kernel --two-process -m two_process
```

pytest registers the two options when `tests/kernel` or a file in it is named on the command line.

## Files

| File | Coverage | Tests | Marker |
|---|---|---|---|
| `test_any_grid.py` | any grid size g; equal bits over 20 alternating launches; no atomic instruction in the ISA | 457 | `gpu` |
| `test_argument_gaps_and_duplicates.py` | kernel-argument gaps (which builds take them); duplicate expert ids; the rounding-tie check | 88 | `gpu` |
| `test_backoff.py` | the random wait before a relaunch (host code) | 5 | `gpu` |
| `test_bf16_basics.py` | plan, worker and flag reduction with bf16 weights; integer runs that must be exact | 64 | `gpu` |
| `test_channel_exponents.py` | channel exponents of the q15 partial outputs (`slab_cs`, part of `fast`) | 40 | `gpu` |
| `test_column_frontier.py` | column-frontier reduction (on by default); the two static checks on the seven default builds | 31 | `gpu` |
| `test_compiler_patch.py` | the lit test of the LLVM patch; needs `llc` and `FileCheck`, no GPU | 1 | none |
| `test_decode_plans.py` | decode up to 256 tokens: the compute kernel plans by itself (route plan, token plan) | 382 | `gpu` |
| `test_down_chain.py` | the down phase of a small piece as one chain (`dpu`, on by default) | 135 | `gpu` |
| `test_down_chain_one_unit.py` | the same for a one-unit piece of a one-row tile (`dp1`, on by default) | 102 | `gpu` |
| `test_early_regressions.py` | global expert ids under a mask; two streams of one process; `finish()` relaunches or raises | 22 | `gpu` |
| `test_expert_mask.py` | direct plans under an expert mask; the seam constant of the grid rule | 254 | `gpu` |
| `test_fast.py` | the `fast` preset: what it sets per build, its results, where the op uses it | 30 | `gpu` |
| `test_half_precision_slab.py` | half-size partial outputs (`slab_q15`, part of `fast`) | 342 | `gpu` |
| `test_hot_even.py` | the rows of a hot expert laid evenly over its tiles (on by default) | 73 | `gpu` |
| `test_lds_races.py` | the barrier `sr_sync` and the wait `ring_sync` under delayed wavefronts; 4 controls | 9 | `gpu`, `controls` on some |
| `test_lds_waits.py` | the static LDS check on the seven default builds; `lds_sync` under delayed wavefronts; 3 controls | 13 | `gpu`, `controls` on some |
| `test_lock_goal.py` | `lock_on` through the replayed-prefill rows of the correctness matrix | 7 | `gpu` |
| `test_lock_rule.py` | lock-step row pieces (`lock_on`, part of `fast`): the host rule, the device plan against its mirror; 1 control | 97 | `gpu`, `controls` on some |
| `test_masked_tile_height.py` | the tile height of masked calls | 33 | `gpu` |
| `test_mxfp4_weights.py` | MXFP4 weights at every tile height; 20 alternating launches; no atomic instruction in the ISA; a shared expert | 1,220 | `gpu` |
| `test_narrow_pass_lookahead.py` | deeper load-ahead in the one-unit sweep of one-block tiles (`nla`, on by default) | 117 | `gpu` |
| `test_one_unit_sweep.py` | the one-unit sweep of one-token decode (`g1x`, on by default) | 103 | `gpu` |
| `test_op.py` | `ZMoeOp`: the tile-height rule, the deferred check, a caller's allocator, module hygiene | 47 | `gpu` |
| `test_pass_cut.py` | the pass-aligned cut (`pass_cut`, part of `fast`) | 19 | `gpu` |
| `test_plan_one.py` | the one-launch plan (on by default) against the sorter and the plan tail, buffer for buffer | 59 | `gpu` |
| `test_plan_one_lock.py` | the one-launch plan with the lock rule inside | 79 | `gpu` |
| `test_plan_wait_and_tag_values.py` | the flag wait of the plan; features combined; `TAG_VALUES` rebuilds the first tagged kernel byte for byte | 18 | `gpu` |
| `test_poison_and_ties.py` | no launch reads an unwritten buffer; rounding ties on the TP8 shard; one session per GPU | 41 | `gpu` |
| `test_register_budget.py` | the register budget `zreg`, which changes registers and no bit of y | 51 | `gpu` |
| `test_replay_routing.py` | replayed routing (no launch) | 15 | `gpu` |
| `test_routing_tensors_and_plan_stamp.py` | int64 and strided routing tensors; the plan stamp at 2^31; the directory of the sorter copy | 17 | `gpu` |
| `test_rule_grid.py` | rows at the rule's own grid (g = None), by the rule of the correctness matrix | 18 | `gpu` |
| `test_schedule_slab_frontier.py` | sweep schedule, slab layout and frontier together | 11 | `gpu` |
| `test_shared_gpu.py` | the builds for a shared GPU (`share_n`); the sorter with its barrier; two Z-MoE processes on one GPU | 20 | `gpu`, `two_process` on 2 |
| `test_slab_layout.py` | the block layout of the fp32 partial outputs (on by default) | 37 | `gpu` |
| `test_status_word.py` | how `status()` decodes the status word and the duplicate-id stamp | 1 | `gpu` |
| `test_sweep_schedule.py` | schedule completion in the MXFP4 sweeps (on by default) | 5 | `gpu` |
| `test_work_cut.py` | the work-based cut: host properties, the device table against its host mirror | 41 | `gpu` |

The directory also contains the following files:

| File | Description |
|---|---|
| `conftest.py` | the markers, the options `--controls` and `--two-process`, and the environment switches |
| `goal_matrix.py` | the rows and the rule of the correctness matrix, for the tests that import them. The matrix as a documented benchmark is `benchmarks/correctness_matrix.py` |
| `second_reference.py` | a script with its own inputs and its own reference; it shares no code with the tests |
| `support/inputs.py` | the workloads of `zmoe.workloads` under the kernel's argument names |
| `support/lockchk.py` | a lock plan on the device against its host mirror, word for word |
| `support/float_planner.py` | a float planner, the independent reference of the integer lock rule |
| `support/isa_dump.py` | compiles the DeepSeek-V3 kernel without a launch |
| `support/lds_race.py` | the reproducer of the LDS race; racy on purpose, started only by a control |
| `support/pair.sh`, `support/share.py` | two processes on one GPU, started together, for the two-process tests |
| `support/poison.py` | fills fresh GPU tensors with a pattern |
| `support/session.py` | the lock that keeps one test session per GPU |

## Environment Variables

| Variable | Effect |
|---|---|
| `ZMOE_ROUTING_TRACE=<file>` | the routing trace that replayed routing reads |
| `ZMOE_REPS=<n>` | launches per configuration in the soak tests (default 20) |
| `ZMOE_DSV3_BM=16,32` | tile heights of the DeepSeek-V3 cases of `test_any_grid.py` |
| `ZMOE_W4_BM=16,32,64,128` | tile heights of the DeepSeek-V3 cases of `test_mxfp4_weights.py` |
| `ZMOE_TIE_LOG=<file>` | one JSON line per use of the rounding-tie check |
| `ZMOE_SHARE_N=<n>` | launches per case in the two-process tests (default 200) |
| `ZMOE_LEVERS=<field>[,<field>...]` | every `ZMoeConfig` and `ZMoeOp` a test makes gets these fields set to True unless the test names the field. The acceptance of the tests does not change, so tests that pin the default build are expected to fail in such a run |
| `ZMOE_POISON=ff\|nan\|one\|rand` | every tensor `torch.empty` hands out on the GPU is filled with the pattern first, so that a byte read before it was written shows every time. In such a session 26 tests of `test_poison_and_ties.py` fail: they end by asserting that no pattern is installed |
| `ZMOE_ISA_GUARD=1` | no build is launched before the miscompile detector and the static LDS check have read its final ISA (`zmoe.kernel.checks.guard`). Ten tests launch builds that are only covered this way and are skipped without it |
| `ZMOE_SHARED_OK=1` | do not take the lock of the GPU |
| `ZMOE_LLVM_BIN=<dir>` | the directory with `llc` and `FileCheck` for `test_compiler_patch.py` |

## Release Check

On day 9 this directory had 45 files with 5,684 tests, and we ran every file on system A in 12 processes. In this
run 5,566 tests passed, 118 were skipped and 0 failed. The run is a check that the published tree works, and its
counts are not new numbers of record. The following table lists the skipped tests by reason:

| Skipped | Reason |
|---|---|
| 72 | `test_mxfp4_weights.py`: the case is covered at tile heights 64 and 128 |
| 12 | chain seams and equal-time shares: no direct plan at this tile height |
| 10 | the test runs only with `ZMOE_ISA_GUARD=1` |
| 9 | `test_expert_mask.py`: the grid is covered by its neighbors |
| 8 | controls |
| 2 | two-process tests |
| 2 | `test_slab_layout.py`: the shape does not take the layout |
| 3 | one each: `ZMOE_POISON` is not set, one weight format is enough, `ZMOE_LLVM_BIN` is not set |

We did not run the controls and the two-process tests from this tree. The driver of the two-process tests did run,
but with an idle partner, which amounts to one process on the GPU.

We tested the last state of the kernel on system B on day 8 with 5,695 tests, as docs/06-experiments.md reports.
Of these, 5,584 passed, 111 were skipped and 0 failed. The directory of day 9 had 5,684 of them. Compared test by
test, 5,674 have the same outcome in both runs. The other 10 are the controls and the two-process tests, which ran
on system B and are skipped here. The 11 tests that are missing are listed below.

`goal_matrix.py` ran in the same check. It has 350 rows,
of which 238 pass, 112 pass with rounding ties of h and 0 fail.

We also ran the two files that hold the 10 tests that need `ZMOE_ISA_GUARD=1`, with the variable set. In that
run 72 tests passed, 2 were skipped and 0 failed. The run took 832 s, and the guard read 44 builds and flagged none.

After this check we cut the kernel source down and removed the switches of experiments that no build uses. Their
tests went out of the directory with them. These are six files, among them those of chain seams and of equal-time
shares, single tests in nine of the files that remain, and the entries that named a removed switch
in the lists of other tests. The tests that remain were part of the run of day 9, and section 1 of
benchmarks/README.md describes how we checked that the kernel still compiles to the same instructions. The
exception is `test_down_chain.py`, whose tests of the chain for pieces of up to 8 units now run the chain for
pieces of up to 4, so that 65 of them are new in this form. On day 10 we ran a sample of 966 tests from every
file on system B. In this sample 957 tests passed, 9 were skipped and 0 failed. In a second job on the same day we
ran `test_down_chain.py` whole with `ZMOE_ISA_GUARD=1`, where all 135 tests passed, and the six tests that we added
after the cleanup, which also passed. These six tests check the recompute of a fast build with fp32 partial outputs
and calls above the limits of the one-launch plan. In both jobs the tests of the torch layer, which are one
directory up, read 178 passed and 2 skipped.

## Tests Not Included

Besides the tests of the removed switches, eleven tests of the last state of the kernel are not in this directory.

- Seven tests start FlyDSL's `moe_2stage_a16wmix` as a second process on the same GPU and count the wrong
  results of the first process. On day 8 six of them passed and one was skipped because its control did not fire.
  Their drivers run the baseline through the benchmark code of the experiments, which this directory does not carry.
- Two tests of the compiler patch compile the LLVM IR of an older build of the kernel. That file is not published,
  but the lit test of the patch is here.
- One test with two cases timed a checked call against a frozen copy of an older op.
