"""This script is a minimal reproducer, without Z-MoE, that tests whether an LDS read that is still in flight returns
what a younger asynchronous load into LDS (`buffer_load ... lds`) wrote to the same bytes.

The reproducer is one kernel with g workgroups of 256 lanes, and every wavefront owns 1 KiB of LDS (16 B per lane).
Every iteration does the following:
    ds_write   the lane's 16 B  <- a pattern P(i, lane)            ; s_waitcnt lgkmcnt(0)
    ds_read    the lane's 16 B  -> v                               (issued, NOT waited for)
    [mode "wait": s_waitcnt lgkmcnt(0)]                            (the control: the read is complete first)
    buffer_load ... lds   into the same 1 KiB                      (mode "oob" / "wait": offset out of range -> zeros;
                                                                    mode "mem": 16 B per lane of a buffer that holds SRC)
    s_waitcnt vmcnt(0) lgkmcnt(0)
    count per lane: v == P (right), v == 0 / SRC (the read returned what the younger load wrote), anything else
The order `ds_read ; buffer_load lds ; s_waitcnt lgkmcnt(0)` is what LLVM emitted for the bf16 sweeps of Z-MoE.
The compiler's own wait for the read then sits in front of the first use of v, behind the load.

    python tests/kernel/support/lds_race.py --modes oob,wait,mem --iters 2000 --launches 200 [--g 256]

The kernel is racy on purpose.  Run it only on a GPU that nobody else uses.  test_lds_races.py runs it under the
marker `controls`."""
import argparse
import os
import time

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import Int32 as i32
from flydsl.expr import gpu, rocdl
from flydsl.expr.typing import T  # noqa: F401

from zmoe.kernel.dsl import AUX_SYS, OOB, bst, dma, lds_ld, lds_st, rsrc, uni, v4i, wait_lgkm0

ap = argparse.ArgumentParser()
ap.add_argument("--modes", default="oob,wait,mem")
ap.add_argument("--iters", type=int, default=2000)
ap.add_argument("--launches", type=int, default=200)
ap.add_argument("--g", type=int, default=256)
ap.add_argument("--tag", default="X")
ap.add_argument("--wait", default="")
ap.add_argument("--ready", default="")
ap.add_argument("--stop", default="")
ap.add_argument("--loop", action="store_true")
a = ap.parse_args()
G = a.g
SRC = 0x5A5A1234


def build(mode):
    Shared = fx.struct(type("Shared", (), {"__annotations__": {"buf": fx.Array[fx.Int8, 4096, 16]}}))

    def xr(src: fx.Int64, res: fx.Int64, iters: fx.Int32, g: fx.Int32):
        lds = fx.SharedAllocator().allocate(Shared).peek()
        L = fx.Int32(fx.ptrtoint(lds.buf.ptr))
        tid = fx.Int32(gpu.thread_id("x"))
        bid = fx.Int32(gpu.block_id("x"))
        lane, v = tid % i32(64), uni(tid // i32(64))
        blk = L + v * i32(1024)  # this wavefront's KiB
        cell = blk + lane * i32(16)
        rs = rsrc(src, 1024)
        for i_, st in range(i32(0), iters, i32(1), init=[i32(0), i32(0), i32(0)]):
            pat = ((i32(i_) * i32(40503)) ^ (tid << i32(16)) ^ bid) | i32(1)
            lds_st(cell, 0, fx.Vector.from_elements([pat, pat, pat, pat], fx.Int32), 16)
            wait_lgkm0()
            got = fx.Vector(lds_ld(cell, 0, v4i(), 16))
            if MODE == "wait":
                wait_lgkm0()
            dma(rs, blk, lane * i32(16) if MODE == "mem" else i32(OOB), 0, 16, 0)
            rocdl.s_waitcnt(vmcnt=0)
            wait_lgkm0()
            g0 = i32(got[0])
            new = g0 == i32(SRC if MODE == "mem" else 0)
            ok = g0 == pat
            r = yield [st[0] + new.select(i32(1), i32(0)), st[1] + (ok | new).select(i32(0), i32(1)), st[2] + ok.select(i32(1), i32(0))]
        out = fx.Vector.from_elements([r[0], r[1], r[2], i32(0)], fx.Int32)
        bst(out, rsrc(res, g * i32(256 * 16)), (bid * i32(256) + tid) * i32(16), AUX_SYS)

    MODE = mode
    kern = flyc.kernel(name=f"xrace_{mode}", known_block_size=[256, 1, 1])(xr)

    def launch(src: fx.Int64, res: fx.Int64, iters: fx.Int32, g: fx.Int32, grid: fx.Int32, stream: fx.Stream):
        kern(src, res, iters, g).launch(grid=(fx.Int64(grid), 1, 1), block=(256, 1, 1), stream=stream)

    return flyc.jit(launch)


def run(exe, *args):
    cf = getattr(exe, "_cf", None)
    if cf is not None:
        cf(*args)
    else:
        exe._cf = flyc.compile(exe, *args)


src = torch.full((256,), SRC, dtype=torch.int32, device="cuda")
res = torch.zeros((G * 256, 4), dtype=torch.int32, device="cuda")
st = torch.cuda.current_stream()
ks = {m: build(m) for m in a.modes.split(",")}
for m, k in ks.items():
    run(k, src.data_ptr(), res.data_ptr(), 4, G, G, st)
torch.cuda.synchronize()
if a.ready:
    open(a.ready, "w").write("1")
t0 = time.time()
while a.wait and not os.path.exists(a.wait) and time.time() - t0 < 600:
    time.sleep(0.05)
while True:
    for m, k in ks.items():
        new = other = right = bad_l = 0
        t1 = time.time()
        for _ in range(a.launches):
            run(k, src.data_ptr(), res.data_ptr(), a.iters, G, G, st)
            torch.cuda.synchronize()
            c = res.sum(0).tolist()
            new += c[0]
            other += c[1]
            right += c[2]
            bad_l += int(c[0] + c[1] > 0)
        print(f"[{a.tag}] XRACE mode {m}: launches {a.launches} (g {G}, {a.iters} iterations per lane) with a wrong read {bad_l} | lane-reads {new + other + right}: right {right}, "
              f"the younger load's bytes ({'SRC' if m == 'mem' else 'zeros'}) {new}, other {other} | {time.time() - t1:.1f} s", flush=True)
    if not (a.loop and a.stop and not os.path.exists(a.stop)):
        break
if a.stop and not a.loop:
    open(a.stop, "w").write("1")
