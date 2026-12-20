#!/usr/bin/env python3
"""This script launches kernels of known byte volume to calibrate the request counters of the L2.

The script shows how many bytes one counted request is worth and whether the counters see every byte that passes
between the L2 and memory. Three torch kernels move a known volume, far above the capacity of the L2 caches:

    fill_             stores N GiB, reads nothing
    add(x, 1, out=y)  reads N GiB and stores N GiB
    y.copy_(x)        reads N GiB and stores N GiB

Every kind is launched --reps times. A `CAL {json}` line per kind gives the bytes of one launch and the clock
readings (CLOCK_BOOTTIME, in ns) around each launch, by which parse.py finds its dispatches in the counter file.
On our runs a read request of these kernels was worth 128 B and a write request 64 B. In those runs the counted
bytes over the true bytes were 1.00001 for reads and 1.00000 for writes. torch's `sum` is left out because on an
int32 tensor it casts to int64 first, and one call then reads 3 N GiB and stores 2 N.

Run it under pmc.sh, once per counter set, and then run parse.py on each output directory:

    benchmarks/bytes/pmc.sh out/cal_r TCC_EA0_RDREQ_sum,TCC_EA0_RDREQ_32B_sum,TCC_EA0_RDREQ_64B_sum,TCC_EA0_RDREQ_128B_sum -- python benchmarks/bytes/cal.py
    benchmarks/bytes/pmc.sh out/cal_w TCC_EA0_WRREQ_sum,TCC_EA0_WRREQ_64B_sum,TCC_HIT_sum,TCC_MISS_sum -- python benchmarks/bytes/cal.py
    python benchmarks/bytes/parse.py out/cal_r

The script needs torch and one MI355X with 2 N GiB free, but no FlyDSL. A run takes 2 s per counter set.
"""

import argparse
import json
import time

import torch

p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
p.add_argument("--gib", type=float, default=2.0, help="N: the volume one launch reads or stores")
p.add_argument("--reps", type=int, default=3, help="launches per kind")
a = p.parse_args()
sync = torch.cuda.synchronize
print("CLK " + json.dumps(dict(boot=time.clock_gettime_ns(time.CLOCK_BOOTTIME), mono=time.clock_gettime_ns(time.CLOCK_MONOTONIC), real=time.time_ns())), flush=True)
TOTAL = int(a.gib * (1 << 30))


def now():
    return time.clock_gettime_ns(time.CLOCK_BOOTTIME)


def emit(kind, rd, wr, t):
    print("CAL " + json.dumps(dict(kind=kind, read_bytes=rd, write_bytes=wr, launches=len(t), t=t)), flush=True)


def reps(fn, n=a.reps):
    t = []
    for _ in range(n):
        sync()
        t0 = now()
        fn()
        sync()
        t.append((t0, now()))
    return t


x = torch.empty(TOTAL // 4, dtype=torch.int32, device="cuda")
for s in range(0, x.numel(), 1 << 28):
    x[s : s + (1 << 28)].random_(-(1 << 31), (1 << 31) - 1)
y = torch.empty_like(x)
y.fill_(0)
sync()
nb = x.numel() * 4
emit("torch_fill", 0, nb, reps(lambda: y.fill_(3)))
emit("torch_add_out", nb, nb, reps(lambda: torch.add(x, 1, out=y)))
emit("torch_copy", nb, nb, reps(lambda: y.copy_(x)))
print("CAL done", flush=True)
