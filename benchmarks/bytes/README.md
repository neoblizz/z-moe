# Bytes between the L2 and memory

The workgroups of a call share one memory stream
([docs/04-where-the-time-goes.md](../../docs/04-where-the-time-goes.md)). These scripts count the bytes that pass
through it with the hardware counters at the L2 cache of each XCD, per kernel dispatch, and put the count next to
what the call needs by arithmetic.

| File | What it does | Needs | Time |
|---|---|---|---|
| `pmc.sh` | one `rocprofv3` run with up to four counters around a driver | one MI355X, rocprofv3 of ROCm 7.2.0 | the driver's time |
| `cal.py` | driver: three torch kernels of known byte volume, to calibrate what a request is worth | torch | 2 s |
| `drv.py` | driver: 12 calls of Z-MoE or of the baseline at named points; prints the input, the build and the plan | FlyDSL; the routing trace for replayed routing | 12 to 34 s a point, plus compiles |
| `parse.py` | a counter run -> counter values per call and kernel | Python | seconds |
| `need.py` | the bytes a call needs and the bytes its loops issue, from the plan that `drv.py` printed | Python | seconds |
| `table.py` | the four byte tables in Markdown | Python | seconds |

## The steps

A counter set is at most four counters, so one point takes three runs of the same driver: the read requests by
size (`R`), the write requests with hits and misses (`W`), and what arrives at the L2 (`Q`).

```sh
R=TCC_EA0_RDREQ_sum,TCC_EA0_RDREQ_32B_sum,TCC_EA0_RDREQ_64B_sum,TCC_EA0_RDREQ_128B_sum
W=TCC_EA0_WRREQ_sum,TCC_EA0_WRREQ_64B_sum,TCC_HIT_sum,TCC_MISS_sum
Q=TCC_REQ_sum,TCC_READ_sum,TCC_READ_SECTORS_sum,TCC_WRITE_SECTORS_sum
B=benchmarks/bytes

$B/pmc.sh out/cal_r $R -- python $B/cal.py && python $B/parse.py out/cal_r
$B/pmc.sh out/cal_w $W -- python $B/cal.py && python $B/parse.py out/cal_w

$B/pmc.sh out/z_r $R -- python $B/drv.py --runs default@m64dec && python $B/parse.py out/z_r --json out/z_r.json
$B/pmc.sh out/z_w $W -- python $B/drv.py --runs default@m64dec && python $B/parse.py out/z_w --json out/z_w.json
$B/pmc.sh out/b_r $R -- python $B/drv.py --runs B16/tn=64/kw=4/tk2=128@m64dec && python $B/parse.py out/b_r --json out/b_r.json
$B/pmc.sh out/b_w $W -- python $B/drv.py --runs B16/tn=64/kw=4/tk2=128@m64dec && python $B/parse.py out/b_w --json out/b_w.json

python $B/need.py out/z_r.json out/b_r.json --json out/need.json
python $B/table.py out --held held.json --out out/tables.md
```

The file names matter to `table.py`: `z_` is the default, `f_` the fast variant (`--runs fast@m64dec`), `b_` the
baseline, and `_r`, `_w`, `_q` the three counter sets. Give the baseline the configuration that `held.py --baseline`
names as the fastest for the point, in the spelling that starts with `B`. `--held` takes the json of `held.py` and
adds the time per call; without it the table of bytes against time has no rows.

## What ran in this layout

On day 9, on system B, we ran the steps above without `--held`, with rocprofv3 1.1.0: the calibration and one
counted point, 64-token decode with replayed routing, for the default and for the baseline, each with the read set
and the write set. The eight commands took 98 s, one process after the other on one MI355X.

Calibration, measured: `add` and `copy` read 2,048 MiB in 16,777,216 requests of 128 B and 184 to 216 requests of
64 B, so the counted bytes are 1.00001 of the true ones. `fill_`, `add` and `copy` wrote 2,048 MiB in 33,554,432
requests of 64 B: 1.00000.

One call at 64-token decode (seed 0; mean of the last 8 of 12 calls; MB of 10^6 B):

| Kernel | Read MB, measured | Write MB, measured | Needed read / write MB, computed | Read over needed | L2 hit rate |
|---|---|---|---|---|---|
| Z-MoE default: `zmoe`, one launch | 3,479 | 43.2 | 3,478 / 43.0 | 1.000 | 17.9 % |
| baseline: first kernel | 2,281 | 2.1 | 2,285 / 2.1 | 0.998 | 14.2 % |
| baseline: second kernel | 1,145 | 7.3 | 1,148 / 7.3 | 0.997 | 22.3 % |
| baseline: sorter, two kernels | 0.2 | 1.0 | 0 / 0.9 | | 78.6 % |
| baseline `B16/tn=64/kw=4/tk2=128`: the call, four launches | 3,426 | 10.4 | 3,433 / 10.4 | 0.998 | 17.2 % |

The bytes are those of record ([results/bytes.csv](../../results/bytes.csv), system B, day 7: 3,479.8 and 43.2 MB
for the default, 3,426.1 and 10.4 MB for the baseline). The L2 hit rate of the default is 17.9 % here and 20.4 % in
the record; the baseline's is 17.2 % in both. We do not know why the default's differs.

We did not run the third counter set or the fast variant on day 9. The scripts differ from the ones behind
[results/bytes.csv](../../results/bytes.csv) in three ways. Kernels and weights have their public names. The
calibration of record also used a stream kernel of ours that reads 2 GiB once, which is not published, and it
listed torch's `sum`, which casts an int32 tensor to int64 first and is no kernel of known volume. The run of
day 9 still launched `sum`; we took it out of `cal.py` after that run. `table.py` takes its points from the runs
it is given, where the one of record had a fixed list.

`table.py` printed the numbers above on day 9 and has changed since. On day 10 the script as it is here ran
without a GPU, on an input made up in the format of `parse.py` and `need.py`: it prints its four tables, the
second one with a row per point when `--held` gives the times.
