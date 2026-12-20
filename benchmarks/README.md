# Benchmarks and checks

Every claim of this repository about speed or correctness comes from a script in this directory. Each is a plain
Python or shell script with a docstring that says what it measures, what it needs and how long it takes. This page
lists them and then gives four checks that we ran from this tree on system B, each with its command and the output
it printed. The output bits and the correctness matrix ran on day 9; the build check and the held timing ran on
day 10, with the scripts as they are here. Those runs show that the published tree is the kernel we measured and
that the scripts work. The numbers of record are in [results/](../results) and are older: days 2 to 8.

| Script | What it shows | Needs | Time | Ran in this layout |
|---|---|---|---|---|
| `check_build.py` | the kernels of the seven default builds and of the builds with `fast=True` compile; the miscompile detector and the static LDS check read every final ISA; spill counts; the md5 of every listing | torch, FlyDSL; no GPU | 60 s, with `--fast` 73 s | day 10 |
| `output_bits.py` | the sha256 over the outputs of 94 calls equals the published one | one MI355X with 35 GB free; the routing trace | 126 s, with `--fast` 228 s | day 9 |
| `correctness_matrix.py` | 350 rows of shape, routing and grid size against the fp64 reference, 20 launches each | one MI355X with 40 GB free; the routing trace | 395 s | day 9 |
| `held.py` | time per call and ratios between the default, the fast variant, a second copy of the default (A/A) and the baseline | one MI355X with nothing else on it; the routing trace | 531 s for three points | day 10 |
| `baseline.py`, `points.py` | modules of `held.py`: the baseline at its candidate configurations, point names | | | day 10, through `held.py` |
| `balance.py` | busy time of every workgroup of one call, from stamps the kernel takes itself | one MI355X with 35 GB free | 133 s for one point | day 10 |
| [`bytes/`](bytes) | bytes between the L2 and memory per call and kernel, counted with hardware counters | one MI355X, rocprofv3 | 12 to 34 s per counter set and point | day 9: the calibration and one point, with two of the three counter sets |
| [`trace/`](trace) | thread traces: when the matrix units are busy, where wavefront time goes | one MI355X, rocprofv3, the trace decoder | 1 to 3 minutes a launch | day 10: `matrix_units.py` on a stored export; no new capture |

All of them import `zmoe` from this checkout. The ones that launch the kernel need what the kernel needs
([docs/05-using-it.md](../docs/05-using-it.md)): a ROCm build of torch and a FlyDSL source checkout on `PYTHONPATH`.
Points with replayed routing read the routing trace:

```sh
export PYTHONPATH=/path/to/FlyDSL:$PYTHONPATH
export ZMOE_ROUTING_TRACE=$PWD/benchmarks/routing/qwen3_30b_a3b_swebench_cc.npz
```

The four checks below ran on system B with torch 2.14.1+rocm7.2, each as one command on one MI355X: checks 1 and
4 on day 10, checks 2 and 3 on day 9.

## 1. The published kernel is the measured one: its instructions

`check_build.py` compiles every kernel of a build without launching it and prints the md5 of each final ISA
listing. On day 9 we ran it from this tree, and we ran the same check from the tree that the numbers of record were
measured with, on the same machine and compiler. Then we compared the listings of every build: the compute kernel,
the two plan kernels and the two sorter kernels, for the seven default builds and for the same seven with
`fast=True`. All 70 are equal, so the machine code is the same. The kernel files of the two trees differ in
comments and docstrings, and in one constant of a cost model that only the tests use, which is written as its value. The output below is of day 10, from this tree as it is now, and has the same 70 md5
values.

```sh
python benchmarks/check_build.py
```

```
fp4 h16  : clean   | detector 0 confirmed (plan 0, stale lanes 1) | LDS check 0 violations, plan kernels (2) 0, sorter (2 kernels) detector 0 LDS 0 | spills v 0 s 227, scratch 0 B | ISA md5 6ca96f4dfb51 (32651 lines) plan 68f8629125e9 d08978209914 sorter 2a89df7b4586 08948fe20af6
fp4 h32  : clean   | detector 0 confirmed (plan 0, stale lanes 1) | LDS check 0 violations, plan kernels (2) 0, sorter (2 kernels) detector 0 LDS 0 | spills v 0 s 234, scratch 0 B | ISA md5 1fc5209589f9 (21253 lines) plan e2538d790dcf b05fd04a650d sorter 601e9ccf63c5 445a78d2c393
fp4 h64  : clean   | detector 0 confirmed (plan 0, stale lanes 16) | LDS check 0 violations, plan kernels (2) 0, sorter (2 kernels) detector 0 LDS 0 | spills v 0 s 312, scratch 0 B | ISA md5 7d487f12ad05 (36776 lines) plan 40b8e5d75d82 eda86e645c87 sorter 488c996df8ae 9f862563d40c
fp4 h128 : clean   | detector 0 confirmed (plan 0, stale lanes 1) | LDS check 0 violations, plan kernels (2) 0, sorter (2 kernels) detector 0 LDS 0 | spills v 0 s 164, scratch 0 B | ISA md5 78ec84d91004 (56036 lines) plan c467a65d912b f8edfea86a44 sorter b60b123e1a3b f023615ea16f
bf16 h16 : clean   | detector 0 confirmed (plan 0, stale lanes 8) | LDS check 0 violations, plan kernels (2) 0, sorter (2 kernels) detector 0 LDS 0 | spills v 0 s 276, scratch 0 B | ISA md5 4c0ef4b50d79 (13551 lines) plan 68f8629125e9 d08978209914 sorter 2a89df7b4586 08948fe20af6
bf16 h32 : clean   | detector 0 confirmed (plan 0, stale lanes 8) | LDS check 0 violations, plan kernels (2) 0, sorter (2 kernels) detector 0 LDS 0 | spills v 0 s 296, scratch 0 B | ISA md5 36dfaf97e45d (18564 lines) plan e2538d790dcf b05fd04a650d sorter 601e9ccf63c5 445a78d2c393
bf16 h64 : clean   | detector 0 confirmed (plan 0, stale lanes 4) | LDS check 0 violations, plan kernels (2) 0, sorter (2 kernels) detector 0 LDS 0 | spills v 0 s 288, scratch 0 B | ISA md5 8c4f1753f037 (29384 lines) plan 40b8e5d75d82 eda86e645c87 sorter 488c996df8ae 9f862563d40c
check_build [default]: 7 builds, 7 clean, 0 flagged, 0 not built; 60 s; nothing was launched
```

```sh
HIP_VISIBLE_DEVICES=99 ROCR_VISIBLE_DEVICES=99 python benchmarks/check_build.py --fast
```

```
fp4 h16  : clean   | detector 0 confirmed (plan 0, stale lanes 0) | LDS check 0 violations, plan kernels (2) 0, sorter (2 kernels) detector 0 LDS 0 | spills v 0 s 697, scratch 0 B | ISA md5 4f9e9e173f3f (57221 lines) plan 68f8629125e9 d08978209914 sorter 2a89df7b4586 08948fe20af6
fp4 h32  : clean   | detector 0 confirmed (plan 0, stale lanes 0) | LDS check 0 violations, plan kernels (2) 0, sorter (2 kernels) detector 0 LDS 0 | spills v 0 s 598, scratch 0 B | ISA md5 072ae4d3fdfa (39778 lines) plan e2538d790dcf b05fd04a650d sorter 601e9ccf63c5 445a78d2c393
fp4 h64  : clean   | detector 0 confirmed (plan 0, stale lanes 0) | LDS check 0 violations, plan kernels (2) 0, sorter (2 kernels) detector 0 LDS 0 | spills v 0 s 585, scratch 0 B | ISA md5 cfe8f5881a62 (56659 lines) plan 925c60d0536d a4de020de670 sorter 488c996df8ae 9f862563d40c
fp4 h128 : clean   | detector 0 confirmed (plan 0, stale lanes 0) | LDS check 0 violations, plan kernels (2) 0, sorter (2 kernels) detector 0 LDS 0 | spills v 0 s 116, scratch 0 B | ISA md5 f41039b69a6b (71224 lines) plan c467a65d912b f8edfea86a44 sorter b60b123e1a3b f023615ea16f
bf16 h16 : clean   | detector 0 confirmed (plan 0, stale lanes 8) | LDS check 0 violations, plan kernels (2) 0, sorter (2 kernels) detector 0 LDS 0 | spills v 0 s 276, scratch 0 B | ISA md5 4c0ef4b50d79 (13551 lines) plan 68f8629125e9 d08978209914 sorter 2a89df7b4586 08948fe20af6
bf16 h32 : clean   | detector 0 confirmed (plan 0, stale lanes 8) | LDS check 0 violations, plan kernels (2) 0, sorter (2 kernels) detector 0 LDS 0 | spills v 0 s 296, scratch 0 B | ISA md5 36dfaf97e45d (18564 lines) plan e2538d790dcf b05fd04a650d sorter 601e9ccf63c5 445a78d2c393
bf16 h64 : clean   | detector 0 confirmed (plan 0, stale lanes 4) | LDS check 0 violations, plan kernels (2) 0, sorter (2 kernels) detector 0 LDS 0 | spills v 0 s 288, scratch 0 B | ISA md5 8c4f1753f037 (29384 lines) plan 40b8e5d75d82 eda86e645c87 sorter 488c996df8ae 9f862563d40c
check_build [fast=True]: 7 builds, 7 clean, 0 flagged, 0 not built; 73 s; nothing was launched
```

The second run had the GPU hidden from the process: the check needs none. `fast=True` changes the four MXFP4
builds and leaves the three bf16 builds as they are. The md5 values belong to one compiler, the FlyDSL and LLVM
that [docs/05-using-it.md](../docs/05-using-it.md) pins, without the patch of
[compiler_patches/](../compiler_patches); another compiler gives other listings, and then the verdict column is
what counts.

## 2. The published kernel is the measured one: its output bits

```sh
python benchmarks/output_bits.py
python benchmarks/output_bits.py --fast
```

```
output_bits [default]: 94 of 94 calls equal to the reference; sha256 over all outputs 405685edc9372bf9 (reference 405685edc9372bf9): EQUAL
first differing call: none
retries 0, fallbacks 0; 126 s; torch 2.14.1+rocm7.2 on AMD Instinct MI355X; the reference was written with torch 2.14.1+rocm7.2
output_bits [fast]: 94 of 94 calls without a status word or NaN (this reference has no hash per call); sha256 over all outputs 84c25d0805248bac (reference 84c25d0805248bac): EQUAL
first differing call: none
retries 0, fallbacks 0; 228 s; torch 2.14.1+rocm7.2 on AMD Instinct MI355X; the reference was written with torch 2.14.1+rocm7.2
```

`405685edc9372bf9` is the hash the default has had since day 4, and `84c25d0805248bac` is the fast variant's. Of
the 94 calls of the fast variant, 12 have the default's bits. The fast run above says that its reference has no
hash per call: the reference file then held only the total of the fast variant. Its per-call list in
`output_bits_ref.json` was written by that run, which was the second of two runs of the fast variant on day 9, on
two GPUs, with the same total. The reference holds for the torch build named in the last line, because the weights
are drawn by a torch generator on the GPU.

## 3. The correctness matrix

```sh
python benchmarks/correctness_matrix.py
```

It prints two header lines and then one line per row. The header lines, the first row and the two rows of the
4,096-token point at grids 1 and 257:

```
# Z-MoE correctness matrix: default, 20 launches per row; torch 2.14.1+rocm7.2; AMD Instinct MI355X
# shape  wts   routing                                M rows  act rows/expert    g  err/tol outside ties                                 rel_rms rep     st,retry,fb  status
small    mxfp4 uniform                              300   32  128    9..31       1    0.483      0 -                                   1.65e-03  20/20  (0, 0, 0)    PASS
dsv3     mxfp4 showcase: balanced                  4096  128  256  128..128      1    1.383     18 all (4 flips, 4 tok, 6e-05 ulp)     1.66e-03  20/20  (0, 0, 0)    PASS(ties)
dsv3     mxfp4 showcase: balanced                  4096  128  256  128..128    257    1.383     18 all (4 flips, 4 tok, 6e-05 ulp)     1.66e-03  20/20  (0, 0, 0)    PASS(ties)
```

and at the end

```
# rows with elements outside the tolerance: 112; elements outside per row 1..238; all cleared by flipping at most 4 neurons per token, each within 6e-05 ulp of a bf16 rounding tie of h (limit 1e-03)
# TOTAL rows 350: PASS 238, PASS(ties) 112, FAIL 0; launches 7000; rows that do not repeat bit for bit 0; rows with a status word or a retry 0; largest err/tol 3.232; largest outside 238; 395 s
```

The counts are those of record: 238 PASS, 112 PASS(ties), 0 FAIL ([results/correctness.csv](../results/correctness.csv)).
A row with ties has elements outside the tolerance that are all rounding ties of the intermediate h at bf16: the
kernel rounds h from fp32 accumulators and the reference from fp64. The script accepts a tie only when the exact h
lies within 0.001 ulp of it; the farthest one in this run was 6e-05 ulp away.

## 4. Held timing against the baseline

```sh
python benchmarks/held.py --points showcase,m64dec,m1024real --baseline --aa
```

```
showcase  arena  one region and one y for 3 arms, from the same base; at other addresses than in default: fast: flags, hs, num_valid, pc, ps, rmeta, sorted_e, sorted_ids, sorted_w (its arena 2388 MiB, default 3730 MiB)
showcase  sync   default        h128  2222.8 us (2201.3-2249.5) mean 2224.0 us | first | / baseline 0.8120 (0.8090-0.8151) by mean 0.8125 (0.8094-0.8156)
showcase  sync   fast           h128  2133.3 us (2110.0-2158.3) mean 2133.6 us | / default 0.9597 (0.9577-0.9618) by mean 0.9594 (0.9575-0.9612) | / baseline 0.7793 (0.7781-0.7806) by mean 0.7795 (0.7780-0.7810)
showcase  sync   default~aa     h128  2226.4 us (2195.7-2255.8) mean 2226.0 us | / default 1.0016 (0.9986-1.0047) by mean 1.0009 (0.9978-1.0040) | / baseline 0.8133 (0.8128-0.8139) by mean 0.8132 (0.8126-0.8139)
showcase  sync   baseline             2737.3 us (2725.3-2749.3) mean 2737.2 us | B32/tn=256/tk2=128/xcd2=4, the fastest of 2 candidates held
m64dec    arena  one region and one y for 3 arms, from the same base; at other addresses than in default: fast: flags, hs, num_valid, pc, ps, rmeta, sorted_e, sorted_ids, sorted_w (its arena 268 MiB, default 386 MiB)
m64dec    sync   default        h16    585.3 us (567.6-621.2) mean 590.8 us | first | / baseline 1.1076 (1.1074-1.1078) by mean 1.1123 (1.1120-1.1127) [draws differ: read the mean]
m64dec    sync   fast           h16    560.5 us (539.2-592.5) mean 564.0 us | / default 0.9576 (0.9569-0.9584) by mean 0.9546 (0.9543-0.9549) | / baseline 1.0606 (1.0600-1.0613) by mean 1.0619 (1.0618-1.0619) [draws differ: read the mean]
m64dec    sync   default~aa     h16    585.2 us (567.1-620.2) mean 590.3 us | / default 0.9999 (0.9998-1.0000) by mean 0.9991 (0.9986-0.9995) | / baseline 1.1074 (1.1073-1.1075) by mean 1.1113 (1.1111-1.1115) [draws differ: read the mean]
m64dec    sync   baseline              528.5 us (516.4-553.9) mean 531.2 us | B16/tn=64/kw=4/tk2=128, the fastest of 3 candidates held
m1024real arena  one region and one y for 3 arms, from the same base; at other addresses than in default: fast: flags, hs, lws, num_valid, pc, ps, rmeta, sorted_e, sorted_ids, sorted_w (its arena 2118 MiB, default 1652 MiB)
m1024real sync   default        h64   1204.7 us (1018.7-1355.7) mean 1173.1 us | first | / baseline 1.0120 (1.0065-1.0175) by mean 0.9842 (0.9830-0.9855) [draws differ: read the mean]
m1024real sync   fast           h64   1100.7 us (1006.2-1232.7) mean 1101.3 us | / default 0.9137 (0.9060-0.9215) by mean 0.9388 (0.9378-0.9398) | / baseline 0.9246 (0.9218-0.9275) by mean 0.9240 (0.9218-0.9261) [draws differ: read the mean]
m1024real sync   default~aa     h64   1186.4 us (1027.0-1357.6) mean 1176.5 us | / default 0.9848 (0.9793-0.9904) by mean 1.0029 (1.0028-1.0029) | / baseline 0.9966 (0.9964-0.9968) by mean 0.9870 (0.9858-0.9882) [draws differ: read the mean]
m1024real sync   baseline             1190.4 us (1155.9-1236.3) mean 1192.0 us | B32/tn=256/bnt1=0/tk2=128/xcd2=4/bnt2=0, the fastest of 3 candidates held
default = [default]; fast = [fast=True]; default~aa = [default]; held 6 s x 2 rounds each, statistics over the last 60 % of a hold, 8 rotated draws; us = mean over rounds of the median, mean = of the mean per call; ratios by median, then by mean (mean over rounds of the ratio of means); one arena for all arms (16.4 of 64 GiB used; the region taken over 12/15/15 times); retries 0/0/0, fallbacks 0/0/0; 531 s
RESOLUTION of this run (A/A: default held a second time, as one more instance in the same arena): showcase sync 1.0016 (0.9986-1.0047) by mean 1.0009 (0.9978-1.0040), m64dec sync 0.9999 (0.9998-1.0000) by mean 0.9991 (0.9986-0.9995), m1024real sync 0.9848 (0.9793-0.9904) by mean 1.0029 (1.0028-1.0029); the worst round is 0.0207 from 1 (by mean 0.0040): a ratio nearer to 1 than that is not an effect
```

`showcase` is the 4,096-token balanced point, `m64dec` 64 tokens with replayed decode routing and `m1024real` 1,024
tokens with replayed prefill routing, all on the DeepSeek-V3 layer with MXFP4 weights. A ratio is Z-MoE's time over
the baseline's, so a value below 1 means Z-MoE is faster. Next to the table of record
([results/table_of_record.csv](../results/table_of_record.csv), system B, mode sync, by mean):

| Point | Arm | Mean µs, day 10 | Baseline mean µs, day 10 | Ratio, day 10 | Ratio of record | Difference | A/A of the run, day 10 |
|---|---|---|---|---|---|---|---|
| showcase | default | 2,224.0 | 2,737.2 | 0.8125 | 0.8213 | -0.0088 | 1.0009 |
| showcase | fast | 2,133.6 | 2,737.2 | 0.7795 | 0.7850 | -0.0055 | |
| m64dec | default | 590.8 | 531.2 | 1.1123 | 1.0973 | +0.0150 | 0.9991 |
| m64dec | fast | 564.0 | 531.2 | 1.0619 | 1.0555 | +0.0064 | |
| m1024real | default | 1,173.1 | 1,192.0 | 0.9842 | 0.9686 | +0.0156 | 1.0029 |
| m1024real | fast | 1,101.3 | 1,192.0 | 0.9240 | 0.9077 | +0.0163 | |

The six ratios lie within 0.017 of the ones of record, and each has the class it has there: two wins at the
4,096-token point, two losses at 64-token decode, two wins at 1,024 tokens. The baseline's fastest configuration is
the one of record at all three points. A/A is the resolution inside one run, and all six differences are larger
than it: the table of record is another run, of day 8 and on other MI355X of system B, and these numbers do not
replace it. Three differences are above 0.01, the smallest margin by which the table of record tells a win or a
loss from a tie: the default at `m64dec` and both arms at `m1024real`. The mean times of this run are 1.0 to
3.6 % above those of record, for the baseline as for Z-MoE. The table of record leaves five holds out
([docs/06-experiments.md](../docs/06-experiments.md)); `held.py` reports every hold it times.

On day 10 we also ran the command at `m64dec` alone on system A, in the last check of this tree: the default read
1.130 of the baseline's time and the fast variant 1.077, against 1.102 and 1.052 of record. The class is the same,
and both are 0.025 to 0.028 further from the baseline than the record.

## The other scripts

`balance.py` ran on day 10 on system B at the 4,096-token balanced point, with the op's own grid: 50 stamped
launches out of 3,000 held ones. Over the 50 launches the medians are 1,921.8 µs of busy time per workgroup, a
spread of 7.80 % of that over the device ((max - min) / median) and a max / mean of 1.043. Work takes 88.7 % of
compute-unit time, the wait after the end of work 0.2 % and the reduction 7.6 %. The record of days 6 to 7 for this point, from
another MI355X of system B ([results/balance.csv](../results/balance.csv)), has 1,923.2 µs, 3.18 % and 1.018.

[bytes/](bytes) has its own page. On day 9 its calibration and one counted point ran from this tree: at 64-token
decode the default read 3,479 MB from memory and wrote 43.2 MB in one call, the baseline 3,426 MB and 10.4 MB, as
in the record.

[trace/](trace) has its own page. On day 10 `matrix_units.py` reproduced the row of the default build in
[results/matrix_units_summary.csv](../results/matrix_units_summary.csv) from the stored export of that trace. We
captured no new trace.
