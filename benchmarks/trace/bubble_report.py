#!/usr/bin/env python3
"""This script accounts for every clock tick of every wavefront of a traced launch.

For the wavefronts of one traced launch, the script reports the share of their lifetime spent issuing
instructions, stalled in a pipe, waiting for memory, for LDS or at a barrier, polling, and idle between
instructions, with the sites that cost most. Read the report next to that of matrix_units.py. A stall behind
another wavefront's matrix instruction is time in which the matrix unit works, so this report alone overstates
lost time.

The inputs are directories `ui_output_agent_*_dispatch_*` that trace/capture.sh wrote. The script was checked on
exports of MI355X (gfx950) made with rocprofv3 1.1.0 of ROCm 7.2.0 and the trace decoder 0.1.6. It needs Python
only and no GPU, and a run takes a few minutes per GB of export. `--selftest` runs the accounting on a made-up
export in a second.

The input has the following schema, as observed on the machine:
  se<SE>_sm<SIMD>_sl<SLOT>_wv<ID>.json : {"name","duration","num_insts","num_stitched",
        "wave": {"cu","id","simd","slot","begin","end",
                 "instructions": [[time, category, stall, duration, line], ...],   line -> code.json LineNumber
                 "timeline":     [[state, duration], ...],                         1 IDLE 2 EXEC 3 WAIT 4 STALL
                 "waitcnt":      [[wait_line, [[mem_line, 0], ...]], ...]}}
  occupancy.json : {"<se>": [[time, cu, simd, slot, start(1)/end(0), kernel_id], ...], "dispatches": {id: name}}
  code.json      : {"code": [[ISA, _, LineNumber, Source, Codeobj, Vaddr, Hit, Latency, Stall, Idle], ...]}
  realtime.json  : {"SE<k>": [[gfx_clock, realtime_clock], [..]], "metadata": {"frequency": 100000000}}
Times are trace ticks (multiples of 4 on gfx950). Each SE has its own tick origin, and realtime.json of the export
maps the ticks of every SE to time on one axis (10 ns resolution). Without that file the script stops, because it
has no tick scale of its own.

Time is counted per instruction record in the following classes, which tile the wavefront lifetime exactly:
  exec        issue time of a normal instruction (duration - stall)
  stall_<cat> stall of a normal instruction (pipe could not accept it: VMEM = TCP back-pressure, VALU = shared
              SIMD pipe busy with another wavefront, LDS, ...). Reported, but not counted as a bubble by default.
  wait_mem    s_waitcnt with vmcnt only, or vmcnt+lgkmcnt where the linked outstanding ops include VMEM/FLAT
  wait_lds    s_waitcnt lgkmcnt whose linked outstanding ops are LDS (ds_*)
  wait_smem   s_waitcnt lgkmcnt whose linked outstanding ops are scalar loads (s_load_*) or unknown
  barrier     s_barrier
  sleep_poll  s_sleep / s_nop, plus every instruction matching --poll-regex (e.g. the flag poll loop)
  idle_gap    time between the end of one instruction record and the start of the next
  launch      wave begin -> first instruction (launch latency; cannot be removed by scheduling)
  drain       s_endpgm duration + last instruction -> wave end (store drain)
BUBBLE = wait_mem + wait_lds + wait_smem + barrier + sleep_poll + idle_gap
To include stall_VMEM/stall_FLAT/stall_LDS/stall_SMEM, add --stall-is-bubble. stall_VALU never counts, because
the unit is busy, which is the opposite of a bubble.

Every wavefront is split into two phases, "body" and "tail" (end-of-workgroup reduction), at the first
instruction matching --tail-regex (regex on "ISA | source file:line"), or with --tail-at-first-poll at the first
instruction matching --poll-regex. Without a marker everything is body.

A gfx9 trace carries no reliable workgroup id. Wavefronts on the same (SE, CU) whose begin times are within
--wg-window ticks are taken as one workgroup.

Run the script as follows:
  python3 benchmarks/trace/bubble_report.py <ui_dir> [<ui_dir> ...] [--tail-regex RE | --tail-at-first-poll]
        [--poll-regex RE] [--kernel RE] [--waves N] [--workgroups N] [--top N] [--per-cu]
        [--stall-is-bubble] [--sites N] [--wg-window TICKS] [--json out.json] [--csv workgroups.csv]
  python3 benchmarks/trace/bubble_report.py --selftest
The "BODY (work phase)" line gives the shares of the body alone: exec (MFMA issue / other), stall by pipe,
memory wait (s_waitcnt vmcnt), LDS wait (lgkmcnt), barrier, s_nop / s_sleep, idle gaps.  --sites N adds the body
time by mnemonic and the top N stall / wait sites with their source lines.
"""
import argparse
import csv
import glob
import json
import os
import re
import sys
import tempfile
from collections import defaultdict

STATE = {0: "EMPTY", 1: "IDLE", 2: "EXEC", 3: "WAIT", 4: "STALL"}
CAT = {0: "NONE", 1: "SMEM", 2: "SALU", 3: "VMEM", 4: "FLAT", 5: "LDS", 6: "VALU", 7: "JUMP",
       8: "NEXT", 9: "IMMED", 10: "CONTEXT", 11: "MESSAGE", 12: "BVH"}
BUBBLE_KEYS = ("wait_mem", "wait_lds", "wait_smem", "barrier", "sleep_poll", "idle_gap")
STALL_BUBBLE = ("stall_VMEM", "stall_FLAT", "stall_LDS", "stall_SMEM")
COLS = ("exec", "stall", "wait_mem", "wait_lds", "wait_smem", "barrier", "sleep_poll", "idle_gap", "launch", "drain")


def load_code(d):
    path = os.path.join(d, "code.json")
    code = {}
    if os.path.exists(path):
        for row in json.load(open(path)).get("code") or []:
            if isinstance(row[2], int):
                code.setdefault(row[2], (str(row[0]), str(row[3])))
    return code


class Clock:
    """Per-SE tick -> ns on a common (realtime) axis, from the two anchors that realtime.json of the export holds
    for every SE. There is no other source of the scale, so an export without the file, or an SE without anchors
    in it, ends the run."""

    def __init__(self, d):
        self.d, self.se = d, {}
        path = os.path.join(d, "realtime.json")
        if not os.path.exists(path):
            sys.exit(f"bubble_report: {d} has no realtime.json. The script reads the tick-to-time scale from that file of the export and has none of its own.")
        r = json.load(open(path))
        freq = float(r.get("metadata", {}).get("frequency", 1e8))
        for k, v in r.items():
            if k == "metadata" or len(v) < 2 or v[-1][1] == v[0][1]:
                continue
            hz = (v[-1][0] - v[0][0]) / ((v[-1][1] - v[0][1]) / freq)
            self.se[int(k[2:])] = (v[0][0], v[0][1] / freq * 1e9, hz)
        if not self.se:
            sys.exit(f"bubble_report: {path} holds two anchors for no shader engine: no tick-to-time scale for this export.")
        self.ref = min(a[1] for a in self.se.values())

    def of(self, se):
        if se not in self.se:
            sys.exit(f"bubble_report: realtime.json of {self.d} has no anchors for shader engine {se}: no tick-to-time scale for its wavefronts.")
        return self.se[se]

    def hz(self, se):
        return self.of(se)[2]

    def ns(self, se, tick):
        """Absolute ns on the common axis (relative to the earliest realtime anchor)."""
        g0, r0, hz = self.of(se)
        return (tick - g0) / hz * 1e9 + (r0 - self.ref)

    def dur_ns(self, se, ticks):
        return ticks / self.hz(se) * 1e9


def classify_wait(isa, links, code):
    """s_waitcnt -> wait_mem / wait_lds / wait_smem using the counter names and the linked outstanding ops."""
    has_vm, has_lgkm = "vmcnt" in isa, "lgkmcnt" in isa
    kinds = set()
    for ln, _ in links or []:
        m = code.get(ln, ("", ""))[0].split(" ", 1)[0]
        if m.startswith("ds_"):
            kinds.add("lds")
        elif m.startswith("s_load") or m.startswith("s_buffer_load"):
            kinds.add("smem")
        elif m:
            kinds.add("mem")
    if has_vm and not has_lgkm:
        return "wait_mem"
    if has_lgkm and not has_vm:
        if "lds" in kinds:
            return "wait_lds"
        return "wait_smem" if ("smem" in kinds or not kinds) else "wait_lds"
    if "mem" in kinds or not kinds:
        return "wait_mem"
    return "wait_lds" if "lds" in kinds else "wait_smem"


def wave_metrics(w, code, tail_re, poll_re, tail_at_poll):
    begin, end = w["begin"], w["end"]
    acc = {"body": defaultdict(int), "tail": defaultdict(int)}
    gaps = []  # (ticks, start_tick, class, isa, phase)
    links = {a: b for a, b in (w.get("waitcnt") or [])}
    prev_end, phase, tail_start = begin, "body", None
    insts = w.get("instructions") or []
    n_tail_inst = 0
    sites = {"body": defaultdict(lambda: [0, 0, 0]), "tail": defaultdict(lambda: [0, 0, 0])}  # line -> [hits, exec, non-exec]
    for k, (t, cat, stall, dur, line) in enumerate(insts):
        isa, src = code.get(line, ("?", ""))
        text = isa + " | " + src
        mnem = isa.split(" ", 1)[0]
        is_poll = bool(poll_re is not None and poll_re.search(text))
        if phase == "body" and ((tail_re is not None and tail_re.search(text)) or (tail_at_poll and is_poll)):
            phase, tail_start = "tail", t
        a = acc[phase]
        n_tail_inst += phase == "tail"
        gap = max(t - prev_end, 0)
        if gap:
            cls = "launch" if k == 0 else "idle_gap"
            a[cls] += gap
            gaps.append((gap, prev_end, cls, isa, phase))
        if mnem == "s_waitcnt" or mnem.startswith("s_wait_"):
            cls = "sleep_poll" if is_poll else classify_wait(isa, links.get(line), code)
        elif mnem == "s_barrier":
            cls = "barrier"
        elif mnem in ("s_sleep", "s_nop") or is_poll:
            cls = "sleep_poll"
        elif mnem == "s_endpgm":
            cls = "drain"
        else:
            cls = None
        st_ = sites[phase][line]
        st_[0] += 1
        if cls is not None:
            a[cls] += dur
            st_[2] += dur
            if dur > 4:
                gaps.append((dur, t, cls, isa, phase))
        else:
            a["exec"] += dur - stall
            st_[1] += dur - stall
            st_[2] += stall
            if mnem.startswith("v_mfma"):
                a["x_mfma"] += dur - stall
            if stall:
                a["stall_" + CAT.get(cat, str(cat))] += stall
                gaps.append((stall, t, "stall_" + CAT.get(cat, str(cat)), isa, phase))
        prev_end = max(prev_end, t + dur)
    after = max(end - prev_end, 0)
    acc[phase]["drain"] += after
    states = defaultdict(int)
    for s, d in w.get("timeline") or []:
        states[STATE.get(s, str(s))] += d
    return {"begin": begin, "end": end, "life": end - begin, "n_inst": len(insts), "n_tail_inst": n_tail_inst,
            "tail_start": tail_start, "acc": {p: dict(v) for p, v in acc.items()}, "states": dict(states),
            "gaps": gaps, "sites": {p: {k: list(v) for k, v in d.items()} for p, d in sites.items()}}


def flat(acc, phases=("body", "tail")):
    out = defaultdict(int)
    for p in phases:
        for k, v in acc[p].items():
            if k == "x_mfma":
                out[k] += v
                continue
            out["stall" if k.startswith("stall_") else k] += v
            if k.startswith("stall_"):
                out[k] += v
    return out


def phase_ticks(a):
    return sum(v for k, v in a.items() if k != "x_mfma")


def bubble_of(acc, phase, stall_is_bubble):
    a = acc[phase]
    b = sum(a.get(k, 0) for k in BUBBLE_KEYS)
    if stall_is_bubble:
        b += sum(a.get(k, 0) for k in STALL_BUBBLE)
    return b


def largest_gap(w, phase, stall_is_bubble):
    best = (0, 0, "", "")
    for g in w["gaps"]:
        if g[4] != phase:
            continue
        if g[2] in BUBBLE_KEYS or (stall_is_bubble and g[2] in STALL_BUBBLE):
            if g[0] > best[0]:
                best = (g[0], g[1], g[2], g[3])
    return best


def occupancy(d, kernel_re, clock):
    path = os.path.join(d, "occupancy.json")
    if not os.path.exists(path):
        return None
    occ = json.load(open(path))
    names = occ.get("dispatches", {})
    keep = {int(k) for k, v in names.items() if kernel_re is None or kernel_re.search(str(v))}
    per_cu = defaultdict(list)
    for se, events in occ.items():
        if not se.isdigit():
            continue
        for ev in events:
            t, cu, simd, slot, start, kid = ev[:6]
            if kernel_re is not None and kid not in keep:
                continue
            per_cu[(int(se), cu)].append((clock.ns(int(se), t), 1 if start else -1, simd, slot))
    if not per_cu:
        return None
    t0 = min(e[0] for evs in per_cu.values() for e in evs if e[1] > 0)
    t1 = max(e[0] for evs in per_cu.values() for e in evs)
    cus = {}
    for key, evs in per_cu.items():
        evs.sort(key=lambda e: (e[0], -e[1]))
        first = min(e[0] for e in evs if e[1] > 0)
        last = max(e[0] for e in evs)
        n, empty_in, t_prev, peak, longest = 0, 0.0, first, 0, 0.0
        for t, dv, _, _ in evs:
            if n == 0 and t > t_prev:
                empty_in += t - t_prev
                longest = max(longest, t - t_prev)
            n += dv
            peak = max(peak, n)
            t_prev = t
        cus[key] = {"first_start_ns": first - t0, "last_end_ns": last - t0, "empty_inside_ns": empty_in,
                    "longest_empty_inside_ns": longest, "late_start_ns": first - t0, "early_end_ns": t1 - last,
                    "peak_waves": peak, "starts": sum(1 for e in evs if e[1] > 0),
                    "unoccupied_ns": (first - t0) + empty_in + (t1 - last)}
    return {"t0": t0, "t1": t1, "span_ns": t1 - t0, "cus": cus,
            "kernels": {k: v for k, v in names.items()}}


def group_workgroups(waves, window):
    groups = []
    by_cu = defaultdict(list)
    for w in waves:
        by_cu[(w["dir_idx"], w["se"], w["cu"])].append(w)
    for key in sorted(by_cu):
        ws = sorted(by_cu[key], key=lambda w: w["begin"])
        cur = [ws[0]]
        for w in ws[1:]:
            if w["begin"] - cur[0]["begin"] <= window:
                cur.append(w)
            else:
                groups.append(cur)
                cur = [w]
        groups.append(cur)
    return groups


def pct(a, b):
    return 100.0 * a / b if b else 0.0


def fmt_row(vals, total):
    return " ".join(f"{pct(vals.get(k, 0), total):6.2f}" for k in COLS)


HDR = " ".join(f"{k[:6]:>6s}" for k in COLS)


def report(dirs, a):
    tail_re = re.compile(a.tail_regex) if a.tail_regex else None
    poll_re = re.compile(a.poll_regex) if a.poll_regex else None
    kernel_re = re.compile(a.kernel) if a.kernel else None
    sib = a.stall_is_bubble
    waves, result = [], {"dirs": [], "workgroups": [], "waves": []}
    for di, d in enumerate(dirs):
        code, clock = load_code(d), Clock(d)
        occ = occupancy(d, kernel_re, clock)
        t0 = occ["t0"] if occ else None
        n = 0
        for f in sorted(glob.glob(os.path.join(d, "se*_sm*_sl*_wv*.json"))):
            m = re.search(r"se(\d+)_sm(\d+)_sl(\d+)_wv(\d+)\.json$", f)
            w = json.load(open(f))["wave"]
            wm = wave_metrics(w, code, tail_re, poll_re, a.tail_at_first_poll)
            se = int(m.group(1))
            if t0 is None:
                t0 = clock.ns(se, w["begin"])
            wm.update(dir_idx=di, se=se, simd=int(m.group(2)), slot=int(m.group(3)), wid=int(m.group(4)),
                      cu=w.get("cu"), hz=clock.hz(se), start_ns=clock.ns(se, w["begin"]) - t0,
                      end_ns=clock.ns(se, w["end"]) - t0,
                      tail_start_ns=(clock.ns(se, wm["tail_start"]) - t0) if wm["tail_start"] is not None else None)
            waves.append(wm)
            n += 1
        print(f"\n=== [{di}] {d}")
        print(f"traced wavefronts: {n}   code rows: {len(code)}   SEs with a clock anchor: {len(clock.se)}")
        if not n:
            print("  NO WAVES: nothing ran on --att-target-cu for the traced shader engines (or code.json is null).")
        elif tail_re is not None and not any(w_["tail_start"] is not None for w_ in waves[-n:]):
            print("  WARNING: --tail-regex matched in no wavefront of this capture: the whole lifetime is counted as body.")
        dres = {"dir": d, "waves": n}
        if occ:
            cus = occ["cus"]
            tot_unocc = sum(v["unoccupied_ns"] for v in cus.values())
            worst_late = max(cus.items(), key=lambda kv: kv[1]["late_start_ns"])
            worst_early = max(cus.items(), key=lambda kv: kv[1]["early_end_ns"])
            worst_hole = max(cus.items(), key=lambda kv: kv[1]["longest_empty_inside_ns"])
            print(f"occupancy (all CUs of the traced SEs; kernels {list(occ['kernels'].values())}):")
            print(f"  (SE,CU) pairs hosting wavefronts: {len(cus)}   dispatch span (first start -> last end): "
                  f"{occ['span_ns']/1e3:.2f} us   wavefront starts: {sum(v['starts'] for v in cus.values())}")
            print(f"  CU-unoccupied time inside the span: {pct(tot_unocc, occ['span_ns']*len(cus)):.3f}% of "
                  f"{len(cus)} CUs x span  (late start + holes + early end)")
            print(f"  worst late start: SE{worst_late[0][0]} CU{worst_late[0][1]} +{worst_late[1]['late_start_ns']/1e3:.2f} us;"
                  f"  worst early end: SE{worst_early[0][0]} CU{worst_early[0][1]} -{worst_early[1]['early_end_ns']/1e3:.2f} us;"
                  f"  longest hole: SE{worst_hole[0][0]} CU{worst_hole[0][1]} {worst_hole[1]['longest_empty_inside_ns']/1e3:.2f} us")
            dres["occupancy"] = {"span_ns": occ["span_ns"], "n_cu": len(cus),
                                 "unoccupied_pct": pct(tot_unocc, occ["span_ns"] * len(cus)),
                                 "cus": {f"{k[0]}/{k[1]}": v for k, v in cus.items()}}
            if a.per_cu:
                print("  per CU:  SE CU  first_start_us  last_end_us  empty_inside_us  peak_waves  starts")
                for k in sorted(cus):
                    v = cus[k]
                    print(f"          {k[0]:2d} {k[1]:2d}  {v['first_start_ns']/1e3:13.2f} {v['last_end_ns']/1e3:12.2f} "
                          f"{v['empty_inside_ns']/1e3:16.2f} {v['peak_waves']:11d} {v['starts']:7d}")
        result["dirs"].append(dres)
    if not waves:
        return result

    # ---- per wavefront
    def wave_line(w):
        f = flat(w["acc"])
        lg = largest_gap(w, "body", sib)
        tail = "" if w["tail_start_ns"] is None else f" tail@{w['tail_start_ns']/1e3:8.2f}us"
        return (f"[{w['dir_idx']}] se{w['se']:<2d} cu{w['cu']} sm{w['simd']} sl{w['slot']} wv{w['wid']:<4d} "
                f"{w['start_ns']/1e3:9.2f} {w['end_ns']/1e3:9.2f} {w['life']/w['hz']*1e6:9.2f} {w['n_inst']:7d}  "
                f"{fmt_row(f, w['life'])}  {pct(bubble_of(w['acc'], 'body', sib), w['life']):6.2f} "
                f"{lg[0]/w['hz']*1e6:8.3f} {lg[2]}{tail}")

    print(f"\n--- per traced wavefront (first {a.waves} by start; shares in % of the wavefront lifetime)")
    print(f"dir se cu simd slot wave      start_us    end_us   life_us  n_inst  {HDR}  bodyBB largest_body_gap_us class")
    for w in sorted(waves, key=lambda w: (w["dir_idx"], w["start_ns"], w["se"], w["simd"]))[: a.waves]:
        print(wave_line(w))

    # ---- per workgroup
    groups = group_workgroups(waves, a.wg_window)
    wgs = []
    for g in groups:
        life = sum(w["life"] for w in g)
        f = defaultdict(int)
        accb = {"body": defaultdict(int), "tail": defaultdict(int)}
        for w in g:
            for k, v in flat(w["acc"]).items():
                f[k] += v
            for p in ("body", "tail"):
                for k, v in w["acc"][p].items():
                    accb[p][k] += v
        hz = g[0]["hz"]
        lg = max((largest_gap(w, "body", sib) for w in g), key=lambda x: x[0])
        tails = [w["tail_start_ns"] for w in g if w["tail_start_ns"] is not None]
        tail_ticks = sum(phase_ticks(w["acc"]["tail"]) for w in g)
        wgs.append({"dir_idx": g[0]["dir_idx"], "se": g[0]["se"], "cu": g[0]["cu"], "n_waves": len(g),
                    "start_us": min(w["start_ns"] for w in g) / 1e3, "end_us": max(w["end_ns"] for w in g) / 1e3,
                    "life_us_sum": life / hz * 1e6, "shares": {k: pct(f.get(k, 0), life) for k in COLS},
                    "stall_split": {k: pct(v, life) for k, v in f.items() if k.startswith("stall_")},
                    "body_bubble_pct": pct(bubble_of(accb, "body", sib), life),
                    "tail_pct": pct(tail_ticks, life),
                    "tail_bubble_pct": pct(bubble_of(accb, "tail", sib), life),
                    "tail_start_us": (min(tails) / 1e3) if tails else None,
                    "largest_body_gap_us": lg[0] / hz * 1e6, "largest_body_gap_class": lg[2],
                    "largest_body_gap_isa": lg[3][:50], "_flat": dict(f), "_life": life})
    wgs.sort(key=lambda g: (g["dir_idx"], g["start_us"], g["se"], g["cu"]))
    print(f"\n--- per workgroup ({len(wgs)} groups = wavefronts on one (SE,CU) starting within {a.wg_window} ticks; "
          f"first {a.workgroups}; shares in % of summed wavefront lifetime)")
    print(f"dir se cu nw   start_us    end_us  {HDR}  bodyBB  tail%  tailBB  largest_body_gap_us class")
    for g in wgs[: a.workgroups]:
        print(f"[{g['dir_idx']}] {g['se']:2d} {g['cu']:2d} {g['n_waves']:2d} {g['start_us']:9.2f} {g['end_us']:9.2f}  "
              f"{fmt_row(g['_flat'], g['_life'])}  {g['body_bubble_pct']:6.2f} {g['tail_pct']:6.2f} "
              f"{g['tail_bubble_pct']:6.2f}  {g['largest_body_gap_us']:8.3f} {g['largest_body_gap_class']}")

    # ---- totals
    life = sum(w["life"] for w in waves)
    tot = {"body": defaultdict(int), "tail": defaultdict(int)}
    for w in waves:
        for p in ("body", "tail"):
            for k, v in w["acc"][p].items():
                tot[p][k] += v
    print(f"\n--- totals over {len(waves)} traced wavefronts, {len(wgs)} workgroups, "
          f"{len({(w['dir_idx'], w['se'], w['cu']) for w in waves})} (SE,CU) pairs")
    print(f"phase  {HDR}   (% of summed wavefront lifetime)")
    for p in ("body", "tail"):
        print(f"{p:5s}  {fmt_row(flat(tot, (p,)), life)}")
    print(f"all    {fmt_row(flat(tot), life)}")
    fs = flat(tot)
    print("stall split: " + "  ".join(f"{k}={pct(v, life):.2f}%" for k, v in sorted(fs.items()) if k.startswith("stall_")))
    bb, tb = bubble_of(tot, "body", sib), bubble_of(tot, "tail", sib)
    tail_all = phase_ticks(tot["tail"])
    print(f"BODY BUBBLE  = {pct(bb, life):.3f}% of traced wavefront lifetime "
          f"({'incl.' if sib else 'excl.'} memory/LDS issue stall)")
    print(f"TAIL (reduction) = {pct(tail_all, life):.3f}% of lifetime, of which bubble {pct(tb, life):.3f}%")
    # ---- the body on its own (work phase: wave begin -> first tail instruction)
    body = phase_ticks(tot["body"])
    fb = flat(tot, ("body",))
    if body:
        ex, mf = fb.get("exec", 0), fb.get("x_mfma", 0)
        print(f"BODY (work phase) = {pct(body, life):.2f}% of lifetime; shares of the body: exec {pct(ex, body):.2f}% "
              f"(MFMA issue {pct(mf, body):.2f}%, other {pct(ex - mf, body):.2f}%)  "
              + "  ".join(f"{k} {pct(v, body):.2f}%" for k, v in sorted(fb.items()) if k.startswith("stall_"))
              + f"  wait_mem {pct(fb.get('wait_mem', 0), body):.2f}%  wait_lds {pct(fb.get('wait_lds', 0), body):.2f}%  "
              f"wait_smem {pct(fb.get('wait_smem', 0), body):.2f}%  barrier {pct(fb.get('barrier', 0), body):.2f}%  "
              f"sleep/nop {pct(fb.get('sleep_poll', 0), body):.2f}%  idle_gap {pct(fb.get('idle_gap', 0), body):.2f}%  "
              f"launch {pct(fb.get('launch', 0), body):.3f}%")
        result["body"] = {"pct_of_life": pct(body, life), "exec": pct(ex, body), "mfma": pct(mf, body),
                          **{k: pct(v, body) for k, v in fb.items() if k not in ("exec", "x_mfma")}}
    ft = flat(tot, ("tail",))
    if tail_all:
        print(f"TAIL split, % of lifetime: " + "  ".join(f"{k} {pct(v, life):.2f}" for k, v in sorted(ft.items()) if v and k != "stall"))
    if a.sites:
        agg = {"body": defaultdict(lambda: [0, 0, 0]), "tail": defaultdict(lambda: [0, 0, 0])}
        mn = defaultdict(lambda: [0, 0, 0])
        cache = {}
        for w in waves:
            code = cache.setdefault(w["dir_idx"], load_code(dirs[w["dir_idx"]]))
            for p in ("body", "tail"):
                for ln, v in w["sites"][p].items():
                    key = code.get(ln, ("?", ""))
                    for i in range(3):
                        agg[p][key][i] += v[i]
                    if p == "body":
                        m = key[0].split(" ", 1)[0]
                        if m == "s_waitcnt":
                            m = key[0][:28]
                        for i in range(3):
                            mn[m][i] += v[i]
        print(f"\n--- body time by mnemonic (% of body: total = exec + non-exec; hits per traced wavefront)")
        for m, v in sorted(mn.items(), key=lambda kv: -(kv[1][1] + kv[1][2]))[: a.sites]:
            print(f"  {pct(v[1] + v[2], body):6.2f}%  exec {pct(v[1], body):6.2f}%  non-exec {pct(v[2], body):6.2f}%  hits/wave {v[0] / len(waves):10.1f}  {m}")
        for p, den, name in (("body", body, "body"), ("tail", tail_all, "tail")):
            if not den:
                continue
            print(f"\n--- top {a.sites} {name} sites by non-exec time (stall + wait; % of {name}; hits per traced wavefront; avg ns per hit)")
            hz = sum(w["hz"] for w in waves) / len(waves)
            for key, v in sorted(agg[p].items(), key=lambda kv: -kv[1][2])[: a.sites]:
                print(f"  {pct(v[2], den):6.2f}%  hits/wave {v[0] / len(waves):9.1f}  {v[2] / max(v[0], 1) / hz * 1e9:8.1f} ns  {key[0][:60]:60s} | {key[1]}")
    st = defaultdict(int)
    for w in waves:
        for k, v in w["states"].items():
            st[k] += v
    ssum = sum(st.values())
    print("decoder wave-state timeline: " + "  ".join(f"{k}={pct(v, ssum):.2f}%" for k, v in sorted(st.items())))
    starts = sorted(w["start_ns"] for w in waves)
    ends = sorted(w["end_ns"] for w in waves)
    lifes = sorted(w["life"] / w["hz"] * 1e6 for w in waves)
    print(f"wavefront start (us after first occupancy start): min {starts[0]/1e3:.2f} median {starts[len(starts)//2]/1e3:.2f} "
          f"max {starts[-1]/1e3:.2f};  end: min {ends[0]/1e3:.2f} median {ends[len(ends)//2]/1e3:.2f} max {ends[-1]/1e3:.2f};"
          f"  lifetime us min/median/max {lifes[0]:.2f}/{lifes[len(lifes)//2]:.2f}/{lifes[-1]:.2f}")
    wb = sorted(g["body_bubble_pct"] for g in wgs)
    print(f"per-workgroup body bubble %: min {wb[0]:.3f} median {wb[len(wb)//2]:.3f} p95 {wb[int(0.95*(len(wb)-1))]:.3f} "
          f"max {wb[-1]:.3f}")
    allg = [(g[0] / w["hz"] * 1e6, w, g) for w in waves for g in w["gaps"]
            if g[2] in BUBBLE_KEYS or g[2] in ("launch",) or g[2].startswith("stall_")]
    allg.sort(key=lambda x: -x[0])
    print(f"\n--- top {a.top} single non-exec intervals (us, where, start_us, class, phase, ISA)")
    for us, w, g in allg[: a.top]:
        s_us = (w["start_ns"] + (g[1] - w["begin"]) / w["hz"] * 1e9) / 1e3
        print(f"  {us:9.3f}  [{w['dir_idx']}] se{w['se']} cu{w['cu']} sm{w['simd']} sl{w['slot']} wv{w['wid']:<4d} "
              f"t={s_us:9.2f}  {g[2]:11s} {g[4]:4s} {g[3][:64]}")

    for g in wgs:
        g.pop("_flat"), g.pop("_life")
    result["workgroups"] = wgs
    result["waves"] = [{k: v for k, v in w.items() if k not in ("gaps", "sites", "hz")} for w in waves]
    result["totals"] = {"body_bubble_pct": pct(bb, life), "tail_pct": pct(tail_all, life),
                        "tail_bubble_pct": pct(tb, life), "shares": {k: pct(fs.get(k, 0), life) for k in COLS}}
    if a.json:
        json.dump(result, open(a.json, "w"))
        print(f"\nwrote {a.json}")
    if a.csv:
        with open(a.csv, "w", newline="") as fh:
            wr = csv.writer(fh)
            wr.writerow(["dir", "se", "cu", "n_waves", "start_us", "end_us"] + list(COLS)
                        + ["body_bubble_pct", "tail_pct", "tail_bubble_pct", "tail_start_us", "largest_body_gap_us",
                           "largest_body_gap_class"])
            for g in wgs:
                wr.writerow([dirs[g["dir_idx"]], g["se"], g["cu"], g["n_waves"], f"{g['start_us']:.3f}",
                             f"{g['end_us']:.3f}"] + [f"{g['shares'][k]:.3f}" for k in COLS]
                            + [f"{g['body_bubble_pct']:.3f}", f"{g['tail_pct']:.3f}", f"{g['tail_bubble_pct']:.3f}",
                               "" if g["tail_start_us"] is None else f"{g['tail_start_us']:.3f}",
                               f"{g['largest_body_gap_us']:.4f}", g["largest_body_gap_class"]])
        print(f"wrote {a.csv}")
    return result


def selftest():
    d = tempfile.mkdtemp(prefix="att_selftest_")
    rows = ["; k", "buffer_load_dword v1", "s_waitcnt vmcnt(0)", "v_mfma_f32_16x16x32_f16 v2", "ds_read_b32 v3",
            "s_waitcnt lgkmcnt(0)", "s_barrier", "global_load_dword v9", "s_sleep 1", "global_store_dword v2",
            "s_endpgm"]
    src = ["", "k.py:3", "k.py:4", "k.py:5", "k.py:6", "k.py:6", "k.py:7", "k.py:20", "k.py:21", "k.py:30", "k.py:31"]
    code = {"code": [[r, 0, i, src[i], 1, 4 * i, 1, 0, 0, 0] for i, r in enumerate(rows)]}
    json.dump(code, open(os.path.join(d, "code.json"), "w"))
    # begin 100 | load 110 (dur 4, stall 1) | wait vm 114 dur 30 | mfma 150 (6 gap) dur 16 | ds_read 166 dur 4
    # | wait lgkm 170 dur 8 | barrier 178 dur 12 | [tail] poll load 190 dur 4 | sleep 194 dur 40
    # | store 234 dur 4 stall 2 | endpgm 248 (10 gap) dur 2 | end 254
    inst = [[110, 3, 1, 4, 1], [114, 9, 30, 30, 2], [150, 6, 0, 16, 3], [166, 5, 0, 4, 4], [170, 9, 8, 8, 5],
            [178, 9, 12, 12, 6], [190, 4, 0, 4, 7], [194, 9, 40, 40, 8], [234, 4, 2, 4, 9], [248, 11, 0, 2, 10]]
    wave = {"cu": 1, "id": 0, "simd": 0, "slot": 0, "begin": 100, "end": 254, "instructions": inst,
            "timeline": [[1, 10], [2, 144]], "waitcnt": [[2, [[1, 0]]], [5, [[4, 0]]]]}
    json.dump({"name": "SE0", "duration": 154, "wave": wave}, open(os.path.join(d, "se0_sm0_sl0_wv0.json"), "w"))
    occ = {"0": [[100, 1, 0, 0, 1, 1], [254, 1, 0, 0, 0, 1], [100, 2, 0, 0, 1, 1], [140, 2, 0, 0, 0, 1],
                 [150, 2, 0, 0, 1, 1], [254, 2, 0, 0, 0, 1]], "dispatches": {"1": "k"}, "version": "3.0.0"}
    json.dump(occ, open(os.path.join(d, "occupancy.json"), "w"))
    json.dump({"SE0": [[0, 0], [1000, 100]], "metadata": {"frequency": 100000000}},
              open(os.path.join(d, "realtime.json"), "w"))  # made-up anchors: 1000 ticks in 1 us
    a = argparse.Namespace(tail_regex=None, poll_regex=r"k\.py:2[01]\b", tail_at_first_poll=True, kernel=None,
                           waves=5, workgroups=5, top=5, per_cu=True, stall_is_bubble=False, wg_window=64, sites=5,
                           json=None, csv=None)
    r = report([d], a)
    w = r["waves"][0]
    b, t = w["acc"]["body"], w["acc"]["tail"]
    assert b == {"launch": 10, "exec": 3 + 16 + 4, "stall_VMEM": 1, "wait_mem": 30, "idle_gap": 6, "wait_lds": 8,
                 "barrier": 12, "x_mfma": 16}, b
    assert t == {"sleep_poll": 4 + 40, "exec": 2, "stall_FLAT": 2, "idle_gap": 10, "drain": 2 + 4}, t
    assert phase_ticks(b) + phase_ticks(t) == w["life"] == 154
    g = r["workgroups"][0]
    assert abs(g["body_bubble_pct"] - 100.0 * (30 + 6 + 8 + 12) / 154) < 1e-9, g
    assert abs(g["tail_start_us"] - 0.09) < 1e-9 and abs(g["largest_body_gap_us"] - 0.03) < 1e-9, g
    o = r["dirs"][0]["occupancy"]["cus"]
    assert o["0/1"]["empty_inside_ns"] == 0 and abs(o["0/2"]["empty_inside_ns"] - 10.0) < 1e-9, o
    print("\nselftest OK")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="*")
    ap.add_argument("--tail-regex", help="regex on 'ISA | source'; first match starts the reduction tail")
    ap.add_argument("--poll-regex", default=r"^s_sleep", help="regex on 'ISA | source' marking poll-loop instructions")
    ap.add_argument("--tail-at-first-poll", action="store_true", help="tail starts at the first --poll-regex match")
    ap.add_argument("--kernel", help="regex on kernel name for occupancy events")
    ap.add_argument("--waves", type=int, default=16, help="wavefront rows to print")
    ap.add_argument("--workgroups", type=int, default=40, help="workgroup rows to print")
    ap.add_argument("--top", type=int, default=12)
    ap.add_argument("--per-cu", action="store_true", help="print the per-(SE,CU) occupancy table")
    ap.add_argument("--stall-is-bubble", action="store_true")
    ap.add_argument("--sites", type=int, default=0, help="print the top N stall / wait sites (ISA + source line) and the mnemonic split of the body")
    ap.add_argument("--wg-window", type=int, default=64, help="ticks; wavefront begins closer than this = one workgroup")
    ap.add_argument("--json")
    ap.add_argument("--csv")
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    if not a.dirs:
        ap.error("need at least one ui_output_agent_*_dispatch_* directory")
    report(a.dirs, a)


if __name__ == "__main__":
    sys.exit(main())
