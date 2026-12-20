#!/usr/bin/env python3
"""This script reads from a thread trace when each matrix unit is busy.

A compute unit of the MI355X has four SIMDs, each with one matrix unit, and a matrix unit accepts one matrix
instruction (MFMA) per 16 clock ticks. The script reads the export of one traced launch and prints, over all traced
compute units, how many matrix instructions their matrix units issued and for what share of the time they were
busy. We compare kernels by that share, because a wavefront that is stalled behind another wavefront's matrix
instruction looks idle in a trace viewer while the matrix unit works the whole time.

The script applies one rule to the trace. An instruction record of the export is
[start, category, stall, duration, row]. A matrix instruction is issued at start + stall, and its matrix unit is
busy for the 16 ticks from there. All wavefronts of one SIMD are merged. Ticks become microseconds through the two
rows of realtime.json of that shader engine, read as (tick, stamp in 10 ns). Without that file of the export the
script stops, because it has no tick scale of its own.

The input is a directory `ui_output_agent_*_dispatch_*` that trace/capture.sh wrote (code.json, realtime.json and
one file per wavefront). The script needs numpy and nothing else, and it runs without a GPU.
A run takes about 1 minute per GB of export on one core.

    python benchmarks/trace/matrix_units.py out/att/ui_output_agent_1234_dispatch_9 --npz units.npz

--npz writes, per directory, the busy share of every traced compute unit per bin of --bin-us microseconds (the mean
of its matrix units), with every unit on the time axis of the launch.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

import numpy as np

BUSY = 16  # ticks a matrix unit is busy with one matrix instruction


def read(ui):
    """One export -> {(shader engine, SIMD): [(begin, end, issue ticks of its matrix instructions), ...]} and the
    tick-to-microsecond scale and offset of every shader engine, from realtime.json of the export."""
    code = json.load(open(os.path.join(ui, "code.json")))["code"]
    rows = np.array([i for i, r in enumerate(code) if r[0].split()[:1] and r[0].split()[0].startswith("v_mfma")])
    if not os.path.exists(os.path.join(ui, "realtime.json")):
        sys.exit(f"matrix_units: {ui} has no realtime.json. The script reads the tick-to-time scale from that file of the export and has none of its own.")
    rt = json.load(open(os.path.join(ui, "realtime.json")))
    per = {}
    for f in sorted(glob.glob(os.path.join(ui, "se*_sm*_sl*_wv*.json"))):
        se = int(re.search(r"se(\d+)_", os.path.basename(f)).group(1))
        w = json.load(open(f))["wave"]
        ins = np.array(w["instructions"], np.int64).reshape(-1, 5)
        m = np.isin(ins[:, 4], rows)
        per.setdefault((se, w["simd"]), []).append((w["begin"], w["end"], ins[m, 0] + ins[m, 2]))
    clock = {}
    for se in {se for se, _ in per}:
        q = rt.get(f"SE{se}") or []
        if len(q) < 2 or q[1][1] == q[0][1]:
            sys.exit(f"matrix_units: realtime.json of {ui} has no two rows for shader engine {se}: no tick-to-time scale for its wavefronts.")
        scale = (q[1][0] - q[0][0]) / ((q[1][1] - q[0][1]) / 100.0)
        clock[se] = (scale, q[0][1] / 100.0 - q[0][0] / scale)  # microseconds = tick / scale + offset
    return per, clock


def summarize(ui, bin_us):
    per, clock = read(ui)
    units = sorted(per)
    us = lambda se, tick: tick / clock[se][0] + clock[se][1]  # noqa: E731
    origin = min(us(se, min(b for b, _, _ in v)) for (se, _), v in per.items())
    issues = {u: np.sort(np.concatenate([i for _, _, i in v])) for u, v in per.items()}
    start = {u: us(u[0], min(b for b, _, _ in per[u])) - origin for u in units}
    span = {u: (max(e for _, e, _ in per[u]) - min(b for b, _, _ in per[u])) / clock[u[0]][0] for u in units}
    life = {u: sum(e - b for b, e, _ in per[u]) / clock[u[0]][0] for u in units}
    busy_us = {u: BUSY * len(issues[u]) / clock[u[0]][0] for u in units}
    gaps = np.concatenate([np.diff(issues[u]) for u in units if len(issues[u]) > 1])
    ses = sorted({se for se, _ in units})
    nbin = int(np.ceil(max(start[u] + span[u] for u in units) / bin_us))
    grid = np.zeros((len(ses), nbin), np.float32)
    for u in units:  # every matrix unit on the time axis of the launch; a compute unit is the mean of its matrix units
        t = (issues[u] / clock[u[0]][0] + clock[u[0]][1] - origin) / bin_us
        h = np.zeros(nbin)
        np.add.at(h, t.astype(int).clip(0, nbin - 1), BUSY / clock[u[0]][0] / bin_us)
        grid[ses.index(u[0])] += h / sum(1 for v in units if v[0] == u[0])
    cu_busy = [100 * sum(busy_us[u] for u in units if u[0] == se) / sum(span[u] for u in units if u[0] == se) for se in ses]
    spans = np.array([max(start[u] + span[u] for u in units if u[0] == se) - min(start[u] for u in units if u[0] == se) for se in ses])
    out = dict(
        directory=ui, traced_compute_units=len(ses), matrix_units=len(units), wavefronts=sum(len(v) for v in per.values()),
        matrix_instructions=int(sum(len(i) for i in issues.values())), matrix_instructions_per_matrix_unit=sorted({len(i) for i in issues.values()}),
        wavefronts_resident_per_simd=round(sum(life.values()) / sum(span.values()), 2),
        busy_pct_mean=round(float(np.mean(cu_busy)), 2), busy_pct_min=round(float(np.min(cu_busy)), 2), busy_pct_max=round(float(np.max(cu_busy)), 2),
        busy_pct_of_wavefront_lifetime=round(100 * sum(busy_us.values()) / sum(life.values()), 2),
        unit_span_us_median=round(float(np.median(spans)), 1), unit_span_us_min=round(float(spans.min()), 1), unit_span_us_max=round(float(spans.max()), 1),
        traced_units_span_us=round(float(max(start[u] + span[u] for u in units)), 1),
        issues_closer_than_16_ticks=int((gaps < BUSY).sum()), issues_exactly_16_ticks_apart_pct=round(100 * float((gaps == BUSY).mean()), 2),
    )  # fmt: skip
    arrays = dict(busy=grid, unit_start_us=np.array([min(start[u] for u in units if u[0] == se) for se in ses]), unit_span_us=spans,
                  matrix_instructions=np.array([sum(len(issues[u]) for u in units if u[0] == se) for se in ses]))  # fmt: skip
    return out, arrays


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], epilog="example:  python benchmarks/trace/matrix_units.py out/att/ui_output_agent_1234_dispatch_9")
    ap.add_argument("ui", nargs="+", help="export directories of traced launches, one per kernel")
    ap.add_argument("--bin-us", type=float, default=25 / 3, help="bin width in microseconds of the busy shares in --npz")
    ap.add_argument("--npz", default=None, metavar="FILE", help="write the busy share per compute unit and bin to FILE")
    ap.add_argument("--json", default=None, metavar="FILE", help="write the summaries to FILE")
    a = ap.parse_args()
    summaries, arrays = [], {}
    for k, ui in enumerate(a.ui):
        s, arr = summarize(ui.rstrip("/"), a.bin_us)
        summaries.append(s)
        arrays.update({f"launch{k}_{name}": v for name, v in arr.items()})
        print(f"{ui}\n  {s['wavefronts']} wavefronts on {s['matrix_units']} matrix units of {s['traced_compute_units']} compute units; "
              f"{s['matrix_instructions']:,} matrix instructions, per matrix unit {s['matrix_instructions_per_matrix_unit']}; "
              f"{s['wavefronts_resident_per_simd']:.2f} wavefronts resident per SIMD")  # fmt: skip
        print(f"  matrix units busy {s['busy_pct_mean']:.2f} % of the wall clock (compute units: {s['busy_pct_min']:.2f} to {s['busy_pct_max']:.2f} %), "
              f"{s['busy_pct_of_wavefront_lifetime']:.2f} % of wavefront lifetime")  # fmt: skip
        print(f"  span of a compute unit {s['unit_span_us_median']:.1f} us median ({s['unit_span_us_min']:.1f} to {s['unit_span_us_max']:.1f}), all traced units "
              f"{s['traced_units_span_us']:.1f} us; issues of one matrix unit closer than 16 ticks: {s['issues_closer_than_16_ticks']}; "
              f"exactly 16 ticks apart: {s['issues_exactly_16_ticks_apart_pct']:.2f} %")  # fmt: skip
    if a.npz:
        np.savez_compressed(a.npz, bin_us=a.bin_us, **arrays)
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(summaries, fh, indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
