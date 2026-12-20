#!/usr/bin/env python3
"""This script writes the byte tables, with the counted bytes per call and kernel next to the bytes the call needs.

The script produces four tables in Markdown:

    T1  per point and kernel: bytes between the L2 and memory in one call, the bytes the call needs, the L2 hit rate
    T2  Z-MoE against the baseline: bytes per call and time per call
    T3  the bytes a call needs, by part (weights, x, h, partial outputs, y, plan), next to the count
    T4  what arrives at the L2 against what it fetches from memory: the repeated reads the L2 absorbs

Its inputs are all in one directory:

    {z,f,b}_{r,w,q}.json   parse.py --json of the counter runs of drv.py: z = Z-MoE default, f = Z-MoE fast,
                           b = the baseline; r = read requests of the L2 to memory by size (TCC_EA0_RDREQ_sum and
                           its _32B, _64B, _128B parts), w = write requests with hits and misses (TCC_EA0_WRREQ_sum,
                           TCC_EA0_WRREQ_64B_sum, TCC_HIT_sum, TCC_MISS_sum), q = what arrives at the L2 (TCC_REQ_sum,
                           TCC_READ_sum, TCC_READ_SECTORS_sum, TCC_WRITE_SECTORS_sum)
    need.json              need.py --json: floor, need and issue by arithmetic
    --held FILE            optional: the json of held.py for the same points, for the time per call

Counted values times request sizes are measured: read bytes = 128 RDREQ_128B + 64 RDREQ_64B + 32 RDREQ_32B, write
bytes = 64 WRREQ_64B + 32 (WRREQ - WRREQ_64B) (the sizes are those of `rocprofv3 -L` and of cal.py). L2 hit rate =
HIT / (HIT + MISS). Bytes that arrive at the L2 = 32 READ_SECTORS and 32 WRITE_SECTORS. need and issue are computed.

The script needs Python only and no GPU, and it runs in seconds.

    python benchmarks/bytes/table.py out --held held.json --out out/tables.md
"""
import argparse
import json
import os
import re
import sys

WHO = dict(z="Z-MoE default", f="Z-MoE fast", b="baseline")
ARM = dict(z="default", f="fast", b="baseline")  # the arm names of held.py
MB = 1e6


def kname(k):
    if k == "zmoe":
        return "zmoe"
    if k.startswith("zmoe_"):
        return k
    if k.startswith("gemm1"):
        return "gemm1"
    if k.startswith("gemm2"):
        return "gemm2"
    return "sorter"


def load(raw):
    D = {}  # (point, who) -> kernel -> counters
    runs = {}
    for who in WHO:
        for st in "rwq":
            f = os.path.join(raw, f"{who}_{st}.json")
            if not os.path.exists(f):
                continue
            d = json.load(open(f))
            for r in d["runs"]:
                runs[(r["point"], who)] = r
            for r in d["rows"]:
                k = kname(r["kernel"])
                q = D.setdefault((r["point"], who), {}).setdefault(k, dict(names=set(), c={}, lo={}, hi={}, us_prof={}))
                q["names"].add(r["kernel"])
                for c, v in r["mean"].items():
                    key = (st, c)
                    q["c"][key] = q["c"].get(key, 0.0) + v
                    q["lo"][key] = q["lo"].get(key, 0.0) + r["lo"][c]
                    q["hi"][key] = q["hi"].get(key, 0.0) + r["hi"][c]
                q["us_prof"][st] = q["us_prof"].get(st, 0.0) + r.get("us_prof", 0.0)
    return D, runs


def load_held(path):
    """The json of held.py -> {point: {arm: mean us per call}} of mode sync."""
    out = {}
    for r in json.load(open(path))["records"] if path else []:
        if r["mode"] == "sync":
            out.setdefault(r["point"], {})[r["arm"]] = r.get("by_mean_us", r["mean_us"]) if r["arm"] == "baseline" else r["mean_us"]
    return out


def derive(q):
    c = q["c"]
    g = lambda st, n: c.get((st, f"TCC_{n}_sum"))  # noqa: E731
    o = {}
    if g("r", "EA0_RDREQ") is not None:
        rd, r32, r64, r128 = g("r", "EA0_RDREQ"), g("r", "EA0_RDREQ_32B"), g("r", "EA0_RDREQ_64B"), g("r", "EA0_RDREQ_128B")
        o.update(rd=rd, r32=r32, r64=r64, r128=r128, read=128 * r128 + 64 * r64 + 32 * r32, sizes_ok=abs(rd - r32 - r64 - r128) <= 1e-6 * max(rd, 1) + 2,
                 read_lo=128 * q["lo"][("r", "TCC_EA0_RDREQ_128B_sum")] + 64 * q["lo"][("r", "TCC_EA0_RDREQ_64B_sum")], read_hi=128 * q["hi"][("r", "TCC_EA0_RDREQ_128B_sum")] + 64 * q["hi"][("r", "TCC_EA0_RDREQ_64B_sum")])
    if g("w", "EA0_WRREQ") is not None:
        wr, w64, hit, miss = g("w", "EA0_WRREQ"), g("w", "EA0_WRREQ_64B"), g("w", "HIT"), g("w", "MISS")
        o.update(wr=wr, w64=w64, write=64 * w64 + 32 * (wr - w64), hit=hit, miss=miss, hitrate=hit / max(hit + miss, 1))
    if g("q", "READ_SECTORS") is not None:
        o.update(req=g("q", "REQ"), l2rd=g("q", "READ"), l2read=32 * g("q", "READ_SECTORS"), l2write=32 * g("q", "WRITE_SECTORS"))
    o["us_prof"] = q["us_prof"]
    return o


def tot(d, j):
    return sum(v[j] for v in d.values())


def fmt(x, n=0):
    return "-" if x is None else f"{x:,.{n}f}"


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], epilog="example:  python benchmarks/bytes/table.py out --held held.json --out out/tables.md")
    p.add_argument("dir", help="the directory with the json files of parse.py and need.json")
    p.add_argument("--held", metavar="FILE", help="the json of held.py for the same points: adds the time per call")
    p.add_argument("--out", metavar="FILE", help="write the tables to FILE (default: print them)")
    p.add_argument("--json", metavar="FILE", help="also write the numbers to FILE")
    a = p.parse_args()
    D, runs = load(a.dir)
    PTS = list(dict.fromkeys(pt for pt, _ in D))  # the points in the order of the runs
    need = json.load(open(os.path.join(a.dir, "need.json")))
    held = load_held(a.held)
    L = []
    S = {}
    # ---------------------------------------------------------------- T1: per point and kernel
    L.append("## T1. Per point and kernel: bytes between the L2 and memory in one call (measured), the bytes the call needs (computed)")
    L.append("")
    L.append("read and write MB = counted requests times their sizes, mean of the last calls of a run (min-max of the read count over those calls in brackets when it moves by more than 1 %); "
             "need = need.py (every byte once per reader: per tile for Z-MoE, per row block for the baseline); floor = the active experts' weights, x and y once, the same for every kernel of a point; "
             "hit = HIT / (HIT + MISS) of the L2; 32 B = share of the read requests of 32 B (64 B in brackets; the rest is 128 B); us = held timing, synchronized, by mean (held.py).")
    L.append("")
    L.append("Kernel rows: us = between the profiler's dispatch stamps in the counter run itself (the profiler serializes the dispatches: the split of a call between its kernels, not a call time), in italics.")
    L.append("")
    L.append("| point | kernel | launches | read MB | write MB | need read / write MB | read / need | write / need | (read + write) / floor | L2 hit | 32 B (64 B) | us |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for pt in PTS:
        for who in ("z", "f", "b"):
            if (pt, who) not in D:
                continue
            ks = D[(pt, who)]
            r = runs[(pt, who)]
            nd = need.get(f"{pt}|{r['variant']}")
            order = sorted(ks, key=lambda k: {"sorter": 0, "zmoe_plan1": 0, "gemm1": 1, "gemm2": 2, "zmoe": 3}.get(k, 0))
            T = dict(read=0.0, write=0.0, hit=0.0, miss=0.0, rd=0.0, r32=0.0, r64=0.0, l2read=0.0, l2write=0.0, read_lo=0.0, read_hi=0.0)
            rows = []
            for k in order:
                o = derive(ks[k])
                for f in T:
                    T[f] += o.get(f, 0.0) or 0.0
                if who == "b":
                    nk = nd["kernels"].get(k) if nd else None
                    nr, nw = (tot(nk["read"], 0), tot(nk["write"], 0)) if nk else (None, None)
                else:
                    nr, nw = (tot(nd["read"], 0), tot(nd["write"], 0)) if (nd and k == "zmoe") else (None, None)
                rows.append((k, o, nr, nw))
            us = held.get(pt, {}).get(ARM[who])
            floor = nd["floor"] if nd else None
            lab = f"{WHO[who]}" + (f" `{r['variant']}`" if who == "b" else "")
            for k, o, nr, nw in rows:
                sp = ""
                if o.get("read") and (o["read_hi"] - o["read_lo"]) > 0.01 * o["read"]:
                    sp = f" ({o['read_lo'] / MB:,.0f}-{o['read_hi'] / MB:,.0f})"
                names = "+".join(sorted(n.split("_a16w4")[0] if n.startswith("gemm") else n for n in ks[k]["names"]))
                L.append(f"| {pt} | {lab}: {k if k != 'sorter' else names} | {len(ks[k]['names'])} | {fmt(o.get('read', 0) / MB, 1 if o.get('read', 0) < 1e8 else 0)}{sp} | {fmt(o.get('write', 0) / MB, 1)} | "
                         f"{fmt(nr / MB if nr is not None else None)} / {fmt(nw / MB if nw is not None else None, 1)} | {fmt(o['read'] / nr, 3) if nr and nr >= MB else '-'} | {fmt(o['write'] / nw, 3) if nw and nw >= MB else '-'} | - | "
                         f"{100 * o.get('hitrate', 0):.1f} % | {100 * o.get('r32', 0) / max(o.get('rd', 1), 1):.2f} % ({100 * o.get('r64', 0) / max(o.get('rd', 1), 1):.2f} %) | "
                         f"*{o['us_prof'].get('r', 0):,.1f}* |")
            nr, nw = (tot(nd["read"], 0), tot(nd["write"], 0)) if nd else (None, None)
            tb = T["read"] + T["write"]
            L.append(f"| **{pt}** | **{lab}: the call** | {sum(len(ks[k]['names']) for k in ks)} | **{fmt(T['read'] / MB)}** | **{fmt(T['write'] / MB, 1)}** | {fmt(nr / MB if nr else None)} / {fmt(nw / MB if nw else None, 1)} | "
                     f"**{fmt(T['read'] / nr, 3) if nr else '-'}** | {fmt(T['write'] / nw, 3) if nw else '-'} | {fmt(tb / (floor['read'] + floor['write']), 3) if floor else '-'} | {100 * T['hit'] / max(T['hit'] + T['miss'], 1):.1f} % | "
                     f"{100 * T['r32'] / max(T['rd'], 1):.2f} % ({100 * T['r64'] / max(T['rd'], 1):.2f} %) | {fmt(us, 1)} |")
            S[f"{pt}|{who}"] = dict(read=T["read"], write=T["write"], hit=T["hit"], miss=T["miss"], l2read=T["l2read"], l2write=T["l2write"], need_read=nr, need_write=nw, issue_read=tot(nd["read"], 1) if nd else None,
                                    floor=floor, us=us, variant=r["variant"], facts=nd["facts"] if nd else None, parts=nd if nd else None,
                                    kernels={k: dict(read=o.get("read"), write=o.get("write"), us_prof=o["us_prof"], l2read=o.get("l2read"), l2write=o.get("l2write"), hitrate=o.get("hitrate"), rd=o.get("rd"), r32=o.get("r32"), r64=o.get("r64")) for k, o, _, _ in rows},
                                    rd=T["rd"], r32=T["r32"], r64=T["r64"])
    # ---------------------------------------------------------------- T2: Z-MoE against the baseline
    L.append("")
    L.append("## T2. Z-MoE against the baseline: bytes per call (measured) and time per call (held)")
    L.append("")
    L.append("bytes = read + write of every kernel of the call (T1), of the counted input (seed 0). us = held timing, by mean, on rotated draws of other seeds (held.py). "
             "`share ... explain` = log(bytes ratio) / log(time ratio) at the points where Z-MoE is slower. Rows need --held.")
    L.append("")
    L.append("| point | build | read MB: Z | baseline | write MB: Z | baseline | bytes Z / baseline | us: Z | baseline | time Z / baseline | share of the time gap the bytes explain |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    import math

    for pt in PTS:
        for who in ("z", "f"):
            a_, b_ = S.get(f"{pt}|{who}"), S.get(f"{pt}|b")
            if not a_ or not b_ or not a_["us"] or not b_["us"]:
                continue
            ba, bb = a_["read"] + a_["write"], b_["read"] + b_["write"]
            rb, ua, ub = ba / bb, a_["us"], b_["us"]
            rt = ua / ub
            ex = f"{math.log(rb) / math.log(rt):.2f}" if rt > 1.015 else "(Z-MoE is faster)" if rt < 0.985 else "(tie)"
            L.append(f"| {pt} | {WHO[who].replace('Z-MoE ', '')} | {a_['read'] / MB:,.0f} | {b_['read'] / MB:,.0f} | {a_['write'] / MB:,.1f} | {b_['write'] / MB:,.1f} | **{rb:.3f}** | {ua:,.1f} | {ub:,.1f} | **{rt:.3f}** | "
                     f"{ex} |")
    # ---------------------------------------------------------------- T3: parts
    L.append("")
    L.append("## T3. The bytes a call needs, by part (computed; MB; `need (issue)` where the loops load a part more than once), next to the count (measured)")
    L.append("")
    L.append("| point | kernel | tiles / blocks, pieces | weights gate + up + down | x | h read | partials read | y read | plan | read: need | issue | counted | h written | partials written | y written | write: need | counted | floor read + write |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")

    def pc(v):
        return f"{v[0] / MB:,.0f}" + (f" ({v[1] / MB:,.0f})" if v[1] != v[0] else "")

    for pt in PTS:
        for who in ("z", "f", "b"):
            s = S.get(f"{pt}|{who}")
            if not s or not s["parts"]:
                continue
            nd = s["parts"]
            rd, wr, fc = nd["read"], nd["write"], nd["facts"]
            w = [sum(rd[k][j] for k in ("w_gate", "w_up", "w_down") if k in rd) for j in (0, 1)]
            z = [0, 0]
            L.append(f"| {pt} | {WHO[who]} | {fc['tiles']}{', ' + str(fc['pieces']) if 'pieces' in fc else ''} (BM {fc['BM']}) | {pc(w)} | {pc(rd.get('x', z))} | {pc(rd.get('h', z))} | {pc(rd.get('slab', z))} | {pc(rd.get('y', z))} | {pc(rd.get('plan', z))} | "
                     f"{tot(rd, 0) / MB:,.0f} | {tot(rd, 1) / MB:,.0f} | **{s['read'] / MB:,.0f}** | {pc(wr.get('h', z))} | {pc(wr.get('slab', z))} | {pc(wr.get('y', z))} | {tot(wr, 0) / MB:,.1f} | **{s['write'] / MB:,.1f}** | {(nd['floor']['read'] + nd['floor']['write']) / MB:,.0f} |")
    # ---------------------------------------------------------------- T4: the L2's side
    L.append("")
    L.append("## T4. What arrives at the L2 against what it fetches from memory (measured): the repeated reads the L2 absorbs")
    L.append("")
    L.append("arrive = 32 B times TCC_READ_SECTORS (the read requests of the compute units' L1 caches); from memory = T1; issue = need.py (the loads as written; the L1 absorbs repeats inside a workgroup before they reach the L2). "
             "`beyond need` = from memory - need = bytes fetched again from memory.")
    L.append("")
    L.append("| point | kernel | issue MB | arrive at L2 MB | from memory MB | need MB | served by the L2 MB | beyond need MB | beyond need / (read + write) | writes arriving MB | written to memory MB |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for pt in PTS:
        for who in ("z", "f", "b"):
            s = S.get(f"{pt}|{who}")
            if not s or not s.get("l2read"):
                continue
            L.append(f"| {pt} | {WHO[who]} | {fmt(s['issue_read'] / MB if s['issue_read'] else None)} | {s['l2read'] / MB:,.0f} | {s['read'] / MB:,.0f} | {fmt(s['need_read'] / MB if s['need_read'] else None)} | {(s['l2read'] - s['read']) / MB:,.0f} | "
                     f"{fmt((s['read'] - s['need_read']) / MB) if s['need_read'] else '-'} | {100 * (s['read'] - s['need_read']) / (s['read'] + s['write']):+.1f} % | {s['l2write'] / MB:,.1f} | {s['write'] / MB:,.1f} |")
    txt = "\n".join(L) + "\n"
    if a.out:
        open(a.out, "w").write(txt)
    else:
        sys.stdout.write(txt)
    if a.json:
        json.dump(S, open(a.json, "w"), indent=1, default=lambda o: sorted(o) if isinstance(o, set) else str(o))


if __name__ == "__main__":
    sys.exit(main())
