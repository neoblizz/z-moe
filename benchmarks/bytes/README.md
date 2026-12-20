# Byte Counts

The workgroups of a call share one memory stream, as [4. Where the Time Goes](../../docs/04-where-the-time-goes.md) describes.
The scripts in this directory count the bytes that pass through this stream for each kernel dispatch, using the
hardware counters at the L2 cache of each XCD. They put the count next to the number of bytes that the call needs,
which we compute by arithmetic.

| File | Description | Requirements | Time |
|---|---|---|---|
| `pmc.sh` | one `rocprofv3` run with up to four counters around a driver | one MI355X, rocprofv3 of ROCm 7.2.0 | the driver's time |
| `cal.py` | driver: three torch kernels of known byte volume, to calibrate what a request is worth | torch | 2 s |
| `drv.py` | driver: 12 calls of Z-MoE or of the baseline at named points; prints the input, the build and the plan | FlyDSL; the routing trace for replayed routing | 12 to 34 s a point, plus compiles |
| `parse.py` | a counter run -> counter values per call and kernel | Python | seconds |
| `need.py` | the bytes a call needs and the bytes its loops issue, from the plan that `drv.py` printed | Python | seconds |
| `table.py` | the four byte tables in Markdown | Python | seconds |

## Steps

A counter set holds at most four counters, so one point takes three runs of the same driver. The first run counts
the read requests by size (`R`), the second the write requests with hits and misses (`W`), and the third what
arrives at the L2 (`Q`).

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

`table.py` recognizes its inputs by their file names. The prefix `z_` stands for the default, `f_` for the
fast variant (`--runs fast@m64dec`) and `b_` for the baseline, and the suffixes `_r`, `_w` and `_q` stand
for the three counter sets. For the baseline, pass the configuration that `held.py --baseline` names as the
fastest for the point, in the spelling that starts with `B`. The option `--held` takes the json of `held.py`
and adds the time per call. Without it the table of bytes against time has no rows.

## What We Ran

On day 9 we ran the steps above on system B with rocprofv3 1.1.0 and without `--held`. The run covered the calibration
and one counted point, 64-token decode with replayed routing, for the default and for the baseline, each with the read
set and the write set. The eight commands ran one after the other on one MI355X and took 98 s.

In the calibration, `add` and `copy` read 2,048 MiB, and we measured 16,777,216 requests of 128 B and 184 to 216
requests of 64 B for these reads. The counted bytes are therefore 1.00001 of the true ones. `fill_`, `add` and
`copy` wrote 2,048 MiB, and we measured 33,554,432 requests of 64 B for these writes, so the counted bytes are
1.00000 of the true ones.

The table below shows one call at 64-token decode with seed 0. The read and write columns are measured and
the needed bytes are computed. Each measured value is the mean of the last 8 of 12 calls, and MB stands for 10^6 B.

| Kernel | Read MB | Write MB | Needed read / write MB | Read over needed | L2 hit rate |
|---|---|---|---|---|---|
| Z-MoE default: `zmoe`, one launch | 3,479 | 43.2 | 3,478 / 43.0 | 1.000 | 17.9 % |
| baseline: first kernel | 2,281 | 2.1 | 2,285 / 2.1 | 0.998 | 14.2 % |
| baseline: second kernel | 1,145 | 7.3 | 1,148 / 7.3 | 0.997 | 22.3 % |
| baseline: sorter, two kernels | 0.2 | 1.0 | 0 / 0.9 | | 78.6 % |
| baseline `B16/tn=64/kw=4/tk2=128`: the call, four launches | 3,426 | 10.4 | 3,433 / 10.4 | 0.998 | 17.2 % |

The bytes agree with the record ([results/bytes.csv](../../results/bytes.csv)), which was measured on system B on day 7.
For the default the record has 3,479.8 and 43.2 MB. For the baseline it has 3,426.1 and 10.4 MB. The L2 hit rate of
the default is 17.9 % in this run and 20.4 % in the record, whereas that of the baseline is 17.2 % in both. We do not
know why the hit rate of the default differs.

We did not run the third counter set or the fast variant on day 9. The scripts differ from the ones that
produced [results/bytes.csv](../../results/bytes.csv) in three ways. First, kernels and weights have their public names.
Second, the calibration of record also used a stream kernel of ours that reads 2 GiB once, which is not published.
It also listed torch's `sum`, which casts an int32 tensor to int64 first and is not a kernel of known volume.
The run of day 9 still launched `sum`, and we took it out of `cal.py` after that run. Third, `table.py` takes its
points from the runs that it is given, whereas the script of record had a fixed list.

`table.py` printed the numbers above on day 9 and has changed since then. On day 10 we ran the script as it is
here without a GPU, on a made-up input in the format of `parse.py` and `need.py`. It prints its four tables, and
the second one has a row per point when `--held` gives the times.

One line of `drv.py` also changed on day 10, when we cut the kernel source down. It records the same two values
of a build as before, which it now reads from two properties of the configuration. We ran the driver once
after this change, at 64-token decode on system A and without counters, and it ended without an error.
