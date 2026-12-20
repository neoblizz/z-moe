#!/usr/bin/env python3
"""This script is the driver of a counter run and makes a few full calls of one or more kernels at named points.

For every run of --runs, in order, the script makes --calls full calls of one kernel on the input of one point
(weight set 0, seed 0) and waits for the device after each call. The first call of a run compiles. The script
prints one `RUN {json}` line per run. The line holds the rows per expert of the input and the clock readings
(CLOCK_BOOTTIME, in ns) before and after every call, by which parse.py attributes each dispatch of the counter
file to its call. For Z-MoE it also holds the build and the pieces of the plan, and for the baseline its
configuration and grids. need.py computes from these what the call needs.

A run is written as <kernel>@<point>. The kernel is `default`, `fast`, or a configuration of the baseline as
baseline.py spells it. Use the B spelling, e.g. B16/tn=64/kw=4/tk2=128, because need.py reads the tile sizes from
it. The points are those of points.py.

Run it under pmc.sh once per counter set, with at most four counters in a set:

    benchmarks/bytes/pmc.sh out/z_r TCC_EA0_RDREQ_sum,TCC_EA0_RDREQ_32B_sum,TCC_EA0_RDREQ_64B_sum,TCC_EA0_RDREQ_128B_sum -- \\
        python benchmarks/bytes/drv.py --runs default@m64dec,default@showcase --trace routing_trace.npz

It also serves as the driver of a thread trace (trace/capture.sh).

The script needs one MI355X with about 35 GB free, FlyDSL, and the routing trace for points with replayed routing.
It takes 12 to 34 s a point when the kernels are in FlyDSL's cache.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(os.path.dirname(HERE)), os.path.dirname(HERE)]  # the checkout and benchmarks/

import torch  # noqa: E402

from points import point  # noqa: E402


def now():
    return time.clock_gettime_ns(time.CLOCK_BOOTTIME)


class ZArm:
    """Z-MoE as the tree's op, default or fast."""

    side = "z"

    def __init__(self, name, sets):
        from zmoe import backend

        W = sets[0][0]
        self.op = backend.kernel_op(W.H, W.I, W.E, W.K, packed=sets[0][1], fast=name == "fast")
        self.H, self.out = W.H, None

    def prep(self, M):
        self.out = torch.full((M, self.H), float("nan"), dtype=torch.bfloat16, device="cuda")
        self.b = self.op.build_for(M)

    def call(self, inp, ws):
        self.op(inp.x, inp.topk_ids, inp.topk_weights, y=self.out)

    def status(self):
        return (self.op.status(), self.op.retries, self.op.fallbacks)


def z_info(v, M, counts):
    """The build of the call and the pieces of its plan, from the host mirrors of the kernel's schedule."""
    from zmoe.kernel import zmoe as kernel

    b = v.b
    c = b.cfg
    nm = c.nm
    d = dict(BM=c.BM, U=c.U, nm=nm, slab_half=c.slab_half, slab_bytes=c.slab_bytes, h_bytes=c.h_bytes, direct=c.direct_ok(M), status=str(v.status()),
             g_slots={n: list(c.g_slots(n)) for n in range(1, nm + 1)}, nbd={n: c.nbd(n) for n in range(1, nm + 1)}, ncp={n: c.ncp(n) for n in range(1, nm + 1)},
             lay={n: [c.XB, c.NFC] for n in range(1, nm + 1)}, w1_bytes=c.w1_bytes, w2_bytes=c.w2_bytes, s1_bytes=c.s1_bytes, s2_bytes=c.s2_bytes,
             CUS=c.CUS, XCDS=c.XCDS, K=c.K, H=c.H, I=c.I, E=c.E)  # fmt: skip
    if d["direct"] == 0:
        nme = [int(n) for n in b.tile_blocks()]
        sch = b.schedule()
        d["plan"] = "sorter"
    else:  # the kernel plans by itself: an expert's rows in tiles of BM rows, experts in id order
        nme = []
        for r in counts:
            while r > 0:
                nme.append(-(-min(r, c.BM) // 16))
                r -= c.BM
        sch = kernel.schedule(len(nme), c.U, c.CUS, c.XCDS, True, c.CUS, c.SEAM)
        d["plan"] = "direct"
    d["nme"] = nme
    d["pieces"] = [[w, [list(map(int, q)) for q in ps]] for w, ps in sch if ps]
    return d


def b_info(v, M, counts):
    d = dict(BM=v.bm)
    for f in ("c1", "c2", "grid1", "grid2", "mb"):
        if hasattr(v, f):
            d[f] = getattr(v, f)
    d["sorted_rows"] = int(v.b["sorted_ids"].numel())
    d["inter_bytes"] = int(v.inter.numel() * 2)
    return d


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], epilog="example:  python benchmarks/bytes/drv.py --runs default@m64dec,fast@m64dec")
    p.add_argument("--runs", required=True, help="comma-separated <kernel>@<point>: default, fast or a baseline configuration; e.g. default@showcase")
    p.add_argument("--calls", type=int, default=12, help="calls per run; the first one compiles")
    p.add_argument("--trace", default=None, metavar="FILE", help="the routing trace (default: the environment variable ZMOE_ROUTING_TRACE)")
    a = p.parse_args()
    from zmoe import workloads

    import baseline

    print("CLK " + json.dumps(dict(boot=now(), mono=time.clock_gettime_ns(time.CLOCK_MONOTONIC), real=time.time_ns())), flush=True)
    W = workloads.make_weights("dsv3", "mxfp4", False, 0)
    packed = W.packed()
    W.gate_up_codes = W.gate_up_scales = W.down_codes = W.down_scales = None
    sets = [(W, packed)]
    sync = torch.cuda.synchronize
    for i, spec in enumerate(a.runs.split(",")):
        var, _, pt = spec.rpartition("@")
        M, routing = point(pt)
        t_a = now()
        v = ZArm(var, sets) if var in ("default", "fast") else baseline.Baseline(var, sets)
        inp = workloads.make_inputs(M, routing, W, 0, trace=a.trace)
        v.prep(M)
        sync()
        t = []
        for _ in range(a.calls):
            sync()
            t0 = now()
            v.call(inp, 0)
            sync()
            t.append((t0, now()))
        counts = [int(q) for q in inp.counts.tolist()]
        rec = dict(i=i, variant=var, point=pt, M=M, routing=routing, calls=a.calls, t_setup=t_a, t=t, active=int(inp.active), counts=counts,
                   us=[round((b_ - a_) / 1e3, 1) for a_, b_ in t])  # fmt: skip
        try:
            rec.update(z_info(v, M, counts) if v.side == "z" else b_info(v, M, counts))
        except Exception as e:  # noqa: BLE001  (the counts are still usable; need.py says which run has no plan)
            rec["info_error"] = f"{type(e).__name__}: {str(e)[:300]}"
        print("RUN " + json.dumps(rec), flush=True)
        del v, inp
        sync()
    print("DRV done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
