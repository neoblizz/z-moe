#!/usr/bin/env python3
"""This script measures the busy time of every workgroup of one call from stamps that the kernel takes itself.

The script shows whether the workgroups of a call finish their work at the same time. The op picks the tile height
of the point, and the measured kernel is the same source built with `ktime=True`, which records up to six clock
reads per workgroup (the 100 MHz reference clock, 10 ns a tick). The script reads them as one time axis for all
workgroups. The plan is made once, then the compute kernel is launched back to back and one launch in --every is
decoded.

    busy   start -> end of work    (kernel entry to the last work instruction, just before the workgroup's flag store)
    wait   end of work -> end of the wait    (default build: until the first columns of this workgroup's share are complete; without the column frontier: until every worker flag is seen)
    red    end of the flag wait -> end    (this workgroup's share of the reduction into y)
    span   first start -> last end of the launch; compute-unit time = grid x span

For each grid the script prints statistics of the busy time over all workgroups that work (median, max - min over
the median, max over mean, coefficient of variation) and the shares of compute-unit time that are work, flag wait
and reduction. Grid `auto` is what the op launches, that is, 256 workgroups of which the kernel's rule picks how
many work. Grid 256 is the caller's grid of 256.

It writes <out>.json (everything) and <out>_g<grid>_workgroups.csv (the launch of median span, one row per
workgroup).

The script needs one MI355X with about 35 GB free, FlyDSL, and the routing trace for points with replayed routing.
The stamped build is a build of its own, so the guard of `zmoe.backend` reads its listing before the first launch,
as for every build.
A run takes about 2 minutes a point with two grids.

    python benchmarks/balance.py --point showcase --out out/balance_showcase
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]  # the checkout (for `import zmoe` without an install) and this directory

import numpy as np  # noqa: E402
import torch  # noqa: E402

from points import point  # noqa: E402

T_WAIT_END = None  # the stamp index of the end of the flag wait; read from the kernel module in main()
T_START = T_WORK_END = T_RED_END = None  # ... and the three of zmoe.kernel.ktime


def st(v):
    v = np.asarray(v, float)
    med = float(np.median(v))
    return dict(n=int(v.size), min=float(v.min()), med=med, mean=float(v.mean()), max=float(v.max()), spread=float(100 * (v.max() - v.min()) / med),
                maxmean=float(v.max() / v.mean()), cv=float(100 * v.std() / v.mean()), p5=float(np.percentile(v, 5)), p95=float(np.percentile(v, 95)))


def one_launch(d, g, worked):
    n = d["ns"][:g] / 1e3
    start, wend, wait_end, rend = n[:, T_START], n[:, T_WORK_END], n[:, T_WAIT_END], n[:, T_RED_END]
    busy = wend - start
    wait = wait_end - wend
    red = rend - wait_end
    isr = ~np.isnan(wait)
    span = float(np.nanmax(rend) - np.nanmin(start))
    tot = g * span
    sh = dict(busy=float(100 * busy[worked].sum() / tot), wait=float(100 * wait[isr].sum() / tot), red=float(100 * red[isr].sum() / tot),
              late_start=float(100 * (start - np.nanmin(start)).sum() / tot), early_exit=float(100 * (np.nanmax(rend) - rend).sum() / tot),
              idle_workgroups=float(100 * busy[~worked].sum() / tot))
    sh["other"] = 100 - sh["busy"] - sh["wait"] - sh["red"]
    return dict(span=span, busy=busy, wait=wait, red=red, start=start, end=rend, isr=isr, shares=sh)


def report(tag, recs, units, worked, g):
    out = dict(tag=tag, g=g, workers=int(worked.sum()), launches=len(recs))
    P = lambda s: print(f"BAL {tag}: {s}", flush=True)  # noqa: E731
    order = np.argsort([r["span"] for r in recs])
    med = recs[order[len(recs) // 2]]
    per = [st(r["busy"][worked]) for r in recs]
    out["span"] = st([r["span"] for r in recs])
    out["per_launch"] = dict(spread=st([p["spread"] for p in per]), maxmean=st([p["maxmean"] for p in per]), cv=st([p["cv"] for p in per]), med=st([p["med"] for p in per]),
                             min=st([p["min"] for p in per]), max=st([p["max"] for p in per]), p95_p5=st([100 * (p["p95"] - p["p5"]) / p["med"] for p in per]))
    b = st(med["busy"][worked])
    out["median_launch"] = dict(span=med["span"], busy=b, shares=med["shares"])
    P(f"grid {g}, workgroups that work {int(worked.sum())}, units per working workgroup {units[worked].min():.0f}..{units[worked].max():.0f}; {len(recs)} launches, "
      f"span median {out['span']['med']:.1f} us (min {out['span']['min']:.1f} max {out['span']['max']:.1f})")
    P(f"busy time per workgroup, median-span launch: median {b['med']:.1f} us, min {b['min']:.1f}, max {b['max']:.1f}, (max-min)/median {b['spread']:.2f} %, "
      f"max/mean {b['maxmean']:.3f}, (p95-p5)/median {100 * (b['p95'] - b['p5']) / b['med']:.2f} %, cv {b['cv']:.2f} %")
    pl = out["per_launch"]
    P(f"over the {len(recs)} launches: (max-min)/median median {pl['spread']['med']:.2f} % (range {pl['spread']['min']:.2f}..{pl['spread']['max']:.2f}); "
      f"max/mean median {pl['maxmean']['med']:.3f} (range {pl['maxmean']['min']:.3f}..{pl['maxmean']['max']:.3f}); (p95-p5)/median median {pl['p95_p5']['med']:.2f} %; "
      f"cv median {pl['cv']['med']:.2f} % (range {pl['cv']['min']:.2f}..{pl['cv']['max']:.2f}); busy median {pl['med']['med']:.1f} us")
    mb = np.mean([r["busy"] for r in recs], axis=0)  # mean over the launches, per workgroup
    m = st(mb[worked])
    out["mean_busy"] = dict(stats=m)
    P(f"busy time per workgroup, MEAN over the launches: median {m['med']:.1f} us, min {m['min']:.1f}, max {m['max']:.1f}, (max-min)/median {m['spread']:.2f} %, "
      f"max/mean {m['maxmean']:.3f}, cv {m['cv']:.2f} %")
    if units[worked].max() > units[worked].min():
        ru = st((mb / np.maximum(units, 1))[worked])
        out["per_unit"] = ru
        P(f"busy per unit of work: (max-min)/median {ru['spread']:.2f} %, max/mean {ru['maxmean']:.3f}, cv {ru['cv']:.2f} %")
    sh = {k: float(np.median([r["shares"][k] for r in recs])) for k in recs[0]["shares"]}
    out["shares"] = sh
    wt = np.concatenate([r["wait"][r["isr"]] for r in recs])
    rd = np.concatenate([r["red"][r["isr"]] for r in recs])
    out["wait_us"], out["red_us"] = st(wt), st(rd)
    P(f"shares of compute-unit time (grid x span), median over the launches: work {sh['busy']:.2f} %, flag wait {sh['wait']:.2f} %, reduction {sh['red']:.2f} %, "
      f"rest {sh['other']:.2f} % (of which late start {sh['late_start']:.2f} %, exited before the last workgroup {sh['early_exit']:.2f} %)")
    P(f"flag wait per reducing workgroup: median {out['wait_us']['med']:.1f} us, max {out['wait_us']['max']:.1f}; reduction: median {out['red_us']['med']:.1f} us, max {out['red_us']['max']:.1f}; "
      f"reducers per launch {int(recs[0]['isr'].sum())}")
    out["workgroups"] = dict(wg=list(range(g)), worked=worked.astype(int).tolist(), units=units.tolist(), start_us=med["start"].tolist(), busy_us=med["busy"].tolist(),
                             wait_us=np.nan_to_num(med["wait"], nan=-1).tolist(), red_us=np.nan_to_num(med["red"], nan=-1).tolist(), end_us=med["end"].tolist(),
                             mean_busy_us=mb.tolist())
    return out


def main():
    global T_WAIT_END, T_START, T_WORK_END, T_RED_END
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], epilog="example:  python benchmarks/balance.py --point showcase --out out/balance_showcase")
    ap.add_argument("--point", default="showcase", help="a point name: showcase, m<M>bal, m<M>uni, m<M>real, m<M>dec")
    ap.add_argument("--seed", type=int, default=0, help="seed of the input")
    ap.add_argument("--launches", type=int, default=50, help="stamped launches that are decoded")
    ap.add_argument("--every", type=int, default=60, help="one launch in this many of the held loop is decoded")
    ap.add_argument("--warm", type=float, default=3.0, help="seconds of held launches before the window")
    ap.add_argument("--grids", default="auto,256", help="grid sizes, comma-separated; auto is the op's own")
    ap.add_argument("--out", default="out/balance", help="prefix of the files written")
    ap.add_argument("--trace", default=None, metavar="FILE", help="the routing trace (default: the environment variable ZMOE_ROUTING_TRACE)")
    a = ap.parse_args()
    import zmoe
    from zmoe import backend, workloads

    ok, why = backend.kernel_available()
    if not ok:
        sys.exit(f"balance: the kernel cannot run here: {why}")
    M, routing = point(a.point)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    W = workloads.make_weights("dsv3", "mxfp4", False, 0)
    op = backend.kernel_op(W.H, W.I, W.E, W.K, packed=W.packed())
    from zmoe.kernel import ktime
    from zmoe.kernel import zmoe as kernel

    T_WAIT_END, T_START, T_WORK_END, T_RED_END = kernel.T_WAIT_END, ktime.T_START, ktime.T_WORK_END, ktime.T_RED_END
    inp = workloads.make_inputs(M, routing, W, a.seed, trace=a.trace)
    y = torch.full((M, W.H), float("nan"), dtype=torch.bfloat16, device="cuda")
    op(inp.x, inp.topk_ids, inp.topk_weights, y=y)
    c = zmoe.tolerance(y, inp.reference())
    b = op.build_for(M)
    cnt = inp.counts
    print(f"BAL DeepSeek-V3 layer, MXFP4, {a.point} (M {M}, {routing}, seed {a.seed}): active experts {inp.active}, rows per expert {int(cnt[cnt > 0].min())}..{int(cnt.max())}; "
          f"{b.cfg.BM} rows a tile; the default call: outside the tolerance {c['n_bad']} of {y.numel()}, rel_rms {c['rel_rms']:.2e}, status {op.status()}", flush=True)  # fmt: skip
    opk = kernel.ZMoe(kernel.ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=b.cfg.BM, w_dtype="fp4", ktime=True), share=b)
    yk = torch.full_like(y, float("nan"))
    res = dict(point=a.point, M=M, routing=routing, tile_rows=b.cfg.BM, active=inp.active, runs=[])
    for gs in a.grids.split(","):
        g = None if gs == "auto" else int(gs)
        gg = 256 if g is None else g
        opk._buffers(M, gg)
        opk.plan(inp.topk_ids, inp.topk_weights, g=g)
        tiles = int(opk.num_valid[0].item()) // opk.cfg.BM
        units = np.zeros(gg)
        worked = np.zeros(gg, bool)
        for i, (_, p) in enumerate(opk.schedule(g)):
            units[i] = sum(b_ - a_ for _, a_, b_ in p)
            worked[i] = len(p) > 0
        for _ in range(5):
            opk.compute(inp.x, yk, g)
            torch.cuda.synchronize()
        opk.finish()
        assert torch.equal(yk.view(torch.int16), y.view(torch.int16)) or g is not None, "the stamped build and the default build differ in their output"
        # The stamped launches are taken out of a held loop, one in --every.
        te = time.time() + a.warm
        while time.time() < te:
            opk.compute(inp.x, yk, g)
            torch.cuda.synchronize()
        recs, us, i = [], [], 0
        t0 = time.time()
        while len(recs) < a.launches:
            q0 = time.perf_counter_ns()
            opk.compute(inp.x, yk, g)
            torch.cuda.synchronize()
            us.append((time.perf_counter_ns() - q0) / 1e3)
            if i % a.every == a.every - 1:
                recs.append(one_launch(opk.kt.decode(), gg, worked))
            i += 1
        t1 = time.time()
        opk.finish()
        tag = f"{a.point} grid {gs}"
        print(f"BAL {tag}: tiles {tiles}; held loop of {i} launches in {t1 - t0:.1f} s ({a.launches} of them decoded): {float(np.median(us)):.1f} us per compute launch "
              "(stamped build, host wall clock)", flush=True)  # fmt: skip
        r = report(tag, recs, units, worked, gg)
        r.update(tiles=tiles, held=dict(us=float(np.median(us))), bits_equal_default=bool(torch.equal(yk.view(torch.int16), y.view(torch.int16))))
        res["runs"].append(r)
        pw = r["workgroups"]
        with open(f"{a.out}_g{gs}_workgroups.csv", "w") as f:
            keys = list(pw)
            f.write(",".join(keys) + "\n")
            for i in range(gg):
                f.write(",".join(f"{pw[k][i]:.2f}" if isinstance(pw[k][i], float) else str(pw[k][i]) for k in keys) + "\n")
    with open(a.out + ".json", "w") as fh:
        json.dump(res, fh)
    print(f"BAL wrote {a.out}.json and {a.out}_g*_workgroups.csv", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
