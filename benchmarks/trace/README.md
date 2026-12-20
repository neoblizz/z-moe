# Thread traces

A thread trace records, for the wavefronts on a few compute units, when every instruction started, how long it
stalled and how long it ran. We used traces for two questions: for what share of a call the matrix units are busy,
and where the rest of the time goes. A traced launch runs under the profiler and is not a timing.

| File | What it does | Needs | Time |
|---|---|---|---|
| `capture.sh` | one `rocprofv3` run around a driver command, with the options a thread trace of this kernel takes | one MI355X, rocprofv3 of ROCm 7.2.0, the trace decoder 0.1.6 | 1 to 3 minutes a launch |
| `matrix_units.py` | per traced compute unit: matrix instructions issued and the share of time its matrix units are busy; writes the busy share per time bin | numpy; an export of `capture.sh` | about 1 minute per GB of export |
| `bubble_report.py` | every tick of every wavefront in one of ten classes (issue, stall, memory wait, LDS wait, scalar-memory wait, barrier, poll, idle gap, launch, drain), with the sites that cost most | Python; an export of `capture.sh` | a few minutes per GB |

The trace decoder is not part of ROCm 7.2.0. Download `rocprof-trace-decoder` 0.1.6 from its upstream release and
pass the directory of `librocprof-trace-decoder.so` to `capture.sh -l`.

## A trace of the 4,096-token point

```sh
benchmarks/trace/capture.sh -r '^zmoe$' -c 4 -e 0xFFFFFFFF -i 9 -b 0x7FFFFFFF -l $DECODER/lib -o out/att -- \
    python benchmarks/bytes/drv.py --runs default@showcase --calls 12
python benchmarks/trace/matrix_units.py out/att/ui_output_agent_*_dispatch_* --npz out/units.npz
python benchmarks/trace/bubble_report.py out/att/ui_output_agent_*_dispatch_* --sites 10
```

`-c 4 -e 0xFFFFFFFF` traces compute unit 4 of each of the 32 shader engines, which is 32 of the 256 compute units,
and `-i 9` picks the launch numbered 9 of the 12 the driver makes. For the baseline, trace its two kernels with
`-r` set to their names (`capture.sh -m discover` lists the kernel names of a driver).

## How to read the two reports

`matrix_units.py` applies one rule: a matrix instruction is issued at the start of its record plus its stall, and
its matrix unit is busy for the 16 ticks from there. On the trace of the default build at the 4,096-token balanced
point (system B, taken between day 6 and day 7) it prints the path of the export and then

```
  128 wavefronts on 128 matrix units of 32 compute units; 22,020,096 matrix instructions, per matrix unit [172032]; 1.00 wavefronts resident per SIMD
  matrix units busy 74.98 % of the wall clock (compute units: 73.56 to 76.28 %), 74.98 % of wavefront lifetime
  span of a compute unit 2138.6 us median (2077.5 to 2173.5), all traced units 2177.2 us; issues of one matrix unit closer than 16 ticks: 0; exactly 16 ticks apart: 91.15 %
```

which is the row `zmoe` of [results/matrix_units_summary.csv](../../results/matrix_units_summary.csv). No two issues
of one matrix unit are closer than 16 ticks, which is the check that the rule places an issue correctly.

`bubble_report.py` counts time per wavefront. A wavefront that is stalled behind another wavefront's matrix
instruction is in the class `stall` while the matrix unit works, so its stall share overstates lost time wherever
more than one wavefront shares a SIMD. The baseline's two kernels keep 1.96 and 3.91 wavefronts resident per SIMD
at this point, Z-MoE 1.00: compare kernels by `matrix_units.py` and use `bubble_report.py` to find the sites.

## What ran in this layout

On day 10 we ran `matrix_units.py` as it is here on the stored export of that Z-MoE trace, on a machine without a
GPU: the three lines above are its output, and it took 63 s for 1.6 GB. `bubble_report.py --selftest` passes. Both
scripts take the scale from ticks to time out of `realtime.json` of the export and stop without that file. We
captured no new trace for this layout, so `capture.sh` is published as ported: it differs from the script that
took the traces of record in its comments, in the default output directory and in the `-l` option, which replaces
a fixed path to the decoder. On day 9 we checked its options with a stand-in for `rocprofv3` that prints its
arguments and its environment: for four sets of options it builds the same command line as the script that took
the traces of record.

An export holds the source paths of the machine it was made on (the map from instructions to source lines). That
is why this repository ships the numbers drawn from the traces ([results/matrix_units.npz](../../results/matrix_units.npz),
[results/trace_calibration.csv](../../results/trace_calibration.csv)) and not the exports.
