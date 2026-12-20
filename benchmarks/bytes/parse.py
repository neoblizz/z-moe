#!/usr/bin/env python3
"""This script reads one counter run of pmc.sh and prints the counters per run and kernel.

For every call of the driver and every kernel it launched, the script shows the counter values of the kernel's
dispatches. The bytes that passed between the L2 and memory follow from the read requests by size and from the
write requests.

It reads <dir>/run.log (the `RUN`, `CAL` and `CLK` lines of drv.py or cal.py) and the counter file that rocprofv3
wrote under <dir> (*counter_collection.csv). Time stamps are also taken from *kernel_trace.csv. Every dispatch is
attributed to a (run, call) twice:

    by time    its start lies between the clock readings of a call (CLOCK_BOOTTIME; the offset to the profiler's
               clock comes from the CLK line when the profiler stamps another clock)
    by order   the dispatches up to and including the n-th launch of the call's last kernel (`zmoe`, `gemm2_*`)
               are call n

The line `attribution` compares the two. Per run and kernel the script prints the dispatches per call and, per
counter, the mean over the last --last calls of the sum over the kernel's dispatches of one call. us_prof is the
kernel's time between the profiler's stamps. The profiler serializes the dispatches, so us_prof is the split of a
call between its kernels and is not a call time. For a calibration run (cal.py) the script prints one `CAL` line
per launch.

The script needs Python only and no GPU, and it runs in seconds.

    python benchmarks/bytes/parse.py out/z_r --json out/z_r.json
"""
import argparse
import bisect
import csv
import glob
import json
import os
import re
import sys
from collections import defaultdict


def find(d, pat):
    f = sorted(glob.glob(os.path.join(d, "**", pat), recursive=True))
    return f[0] if f else None


def load(d):
    """-> (dispatches: id -> dict(name, grid, wg, t0, t1, c={counter: value}), run records, cal records, clk,
    path of the counter file)."""
    disp = {}
    cc = find(d, "*counter_collection.csv")
    if cc is None:
        sys.exit(f"parse.py: no *counter_collection.csv under {d}")
    with open(cc, newline="") as f:
        for r in csv.DictReader(f):
            i = int(r["Dispatch_Id"])
            q = disp.setdefault(i, dict(name=r.get("Kernel_Name", ""), grid=r.get("Grid_Size", ""), wg=r.get("Workgroup_Size", ""), t0=None, t1=None, c={}))
            q["c"][r["Counter_Name"]] = q["c"].get(r["Counter_Name"], 0.0) + float(r["Counter_Value"])
            if r.get("Start_Timestamp"):
                q["t0"], q["t1"] = int(r["Start_Timestamp"]), int(r["End_Timestamp"])
    kt = find(d, "*kernel_trace.csv")
    if kt:
        with open(kt, newline="") as f:
            for r in csv.DictReader(f):
                i = int(r["Dispatch_Id"])
                if i in disp and disp[i]["t0"] is None and r.get("Start_Timestamp"):
                    disp[i]["t0"], disp[i]["t1"] = int(r["Start_Timestamp"]), int(r["End_Timestamp"])
    runs, cals, clk = [], [], None
    for ln in open(os.path.join(d, "run.log"), errors="replace"):
        if ln.startswith("RUN "):
            runs.append(json.loads(ln[4:]))
        elif ln.startswith("CAL {"):
            cals.append(json.loads(ln[4:]))
        elif ln.startswith("CLK "):
            clk = json.loads(ln[4:])
    return disp, runs, cals, clk, cc


def clock_shift(disp, wins, clk):
    """The profiler's timestamps minus CLOCK_BOOTTIME. This is 0, or the offset of the clock (monotonic, realtime)
    under which the most dispatches start inside a call window."""
    ts = sorted(q["t0"] for q in disp.values() if q["t0"] is not None)
    if not ts or not wins:
        return None, 0
    best = (None, -1)
    for nm, off in (("boot", 0), ("mono", (clk or {}).get("mono", 0) - (clk or {}).get("boot", 0)), ("real", (clk or {}).get("real", 0) - (clk or {}).get("boot", 0))):
        n = 0
        for a, b in wins:
            n += bisect.bisect_right(ts, b + off) - bisect.bisect_left(ts, a + off)
        if n > best[1]:
            best = ((nm, off), n)
    return best


LAST = re.compile(r"^(zmoe|gemm2_.*)$")


def attribute(disp, runs):
    """-> {dispatch id: (run, call)} by time and by order, and the line `attribution`, which gives the number of
    dispatches where both exist and differ."""
    wins = [(a, b, ri, ci) for ri, r in enumerate(runs) for ci, (a, b) in enumerate(r["t"])]
    (cl, n_in) = clock_shift(disp, [(a, b) for a, b, _, _ in wins], CLK)
    by_t = {}
    if cl:
        off = cl[1]
        starts = [a + off for a, _, _, _ in wins]
        for i, q in disp.items():
            if q["t0"] is None:
                continue
            k = bisect.bisect_right(starts, q["t0"]) - 1
            if k >= 0 and q["t0"] <= wins[k][1] + off:
                by_t[i] = (wins[k][2], wins[k][3])
    by_o, seq, k = {}, [(ri, ci) for ri, r in enumerate(runs) for ci in range(r["calls"])], 0
    pend = []
    for i in sorted(disp):
        pend.append(i)
        if LAST.match(disp[i]["name"]) and k < len(seq):
            for j in pend:
                by_o[j] = seq[k]
            pend, k = [], k + 1
    both = [i for i in by_t if i in by_o]
    diff = sum(1 for i in both if by_t[i] != by_o[i])
    note = f"attribution: {len(disp)} dispatches; by time {len(by_t)} (clock {cl[0] if cl else None}), by order {len(by_o)} ({k} of {len(seq)} calls closed by their last kernel); both {len(both)}, differing {diff}"
    return by_t, by_o, note


def summarize(disp, runs, att, last):
    out = []
    for ri, r in enumerate(runs):
        per = defaultdict(lambda: defaultdict(lambda: defaultdict(float)))  # kernel -> call -> counter -> sum
        dur = defaultdict(lambda: defaultdict(float))  # kernel -> call -> us between the profiler's start and end stamps
        nd = defaultdict(lambda: defaultdict(int))
        grids = defaultdict(set)
        for i, (rr, ci) in att.items():
            if rr != ri or ci < r["calls"] - last:
                continue
            q = disp[i]
            nd[q["name"]][ci] += 1
            if q["t0"] is not None:
                dur[q["name"]][ci] += (q["t1"] - q["t0"]) / 1e3
            grids[q["name"]].add(q["grid"])
            for c, v in q["c"].items():
                per[q["name"]][ci][c] += v
        for k in sorted(per):
            calls = sorted(per[k])
            ctrs = sorted({c for ci in calls for c in per[k][ci]})
            vals = {c: [per[k][ci][c] for ci in calls] for c in ctrs}
            out.append(dict(run=ri, variant=r["variant"], point=r["point"], kernel=k, calls=len(calls), disp_per_call=sorted(set(nd[k].values())), grid=sorted(grids[k]),
                            mean={c: sum(v) / len(v) for c, v in vals.items()}, lo={c: min(v) for c, v in vals.items()}, hi={c: max(v) for c, v in vals.items()},
                            us_prof=round(sum(dur[k].values()) / max(len(dur[k]), 1), 1)))
    return out


def main():
    global CLK
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], epilog="example:  python benchmarks/bytes/parse.py out/z_r --json out/z_r.json")
    p.add_argument("dir", help="the output directory of one pmc.sh run")
    p.add_argument("--json", metavar="FILE", help="also write the rows to FILE (the input of need.py and table.py)")
    p.add_argument("--last", type=int, default=8, help="calls at the end of a run that are averaged")
    p.add_argument("--all", action="store_true", help="also the kernels that are not FlyDSL's (torch)")
    a = p.parse_args()
    disp, runs, cals, CLK, cc = load(a.dir)
    names = defaultdict(int)
    for q in disp.values():
        names[q["name"]] += 1
    print(f"{a.dir}: {len(disp)} dispatches, {len(names)} kernel names, counters {sorted({c for q in disp.values() for c in q['c']})}")
    if cals:  # calibration: per kind the dispatches inside its windows
        ts = sorted((q["t0"], i) for i, q in disp.items() if q["t0"] is not None)
        wins = [(a_, b_) for c in cals for a_, b_ in c["t"]]
        cl, _ = clock_shift(disp, wins, CLK)
        off = cl[1] if cl else 0
        res = []
        for c in cals:
            for a_, b_ in c["t"]:
                ids = [i for t, i in ts if a_ + off <= t <= b_ + off]
                res.append(dict(kind=c["kind"], read_bytes=c["read_bytes"], write_bytes=c["write_bytes"], disp=[(i, disp[i]["name"][:60], disp[i]["grid"]) for i in ids],
                                c={k: sum(disp[i]["c"].get(k, 0.0) for i in ids) for k in sorted({k for i in ids for k in disp[i]["c"]})}))
        for r in res:
            print(f"CAL {r['kind']:18s} read {r['read_bytes'] / 2**20:8.1f} MiB write {r['write_bytes'] / 2**20:8.1f} MiB | {len(r['disp'])} dispatch(es) {[d_[1] for d_ in r['disp']][:2]} | " + " ".join(f"{k}={v:.0f}" for k, v in r["c"].items()))
        if a.json:
            json.dump(dict(dir=a.dir, clock=cl[0] if cl else None, cal=res), open(a.json, "w"), indent=1)
        return 0
    by_t, by_o, note = attribute(disp, runs)
    print(note)
    ncall = sum(r["calls"] for r in runs)
    att = by_t if len({v for v in by_t.values()}) == ncall else by_o  # by time when every call has dispatches inside its window
    print(f"used: {'by time' if att is by_t else 'by order'}")
    rows = summarize(disp, runs, att, a.last)
    for r in rows:
        if not a.all and not re.match(r"^(zmoe|gemm|moe_|zsort|p0|p23)", r["kernel"]) and "sort" not in r["kernel"]:
            continue
        print(f"{r['point']:10s} {r['variant'][:38]:38s} {r['kernel'][:44]:44s} x{r['disp_per_call']} grid {r['grid']} | " + " ".join(f"{k.replace('TCC_', '').replace('_sum', '')}={v:.4g}" for k, v in r["mean"].items()))
    if a.json:
        json.dump(dict(dir=a.dir, note=note, runs=runs, rows=rows, names=dict(names)), open(a.json, "w"))
    return 0


CLK = None
if __name__ == "__main__":
    sys.exit(main())
