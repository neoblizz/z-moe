"""This script is one process of a two-process run on a shared GPU, and pair.sh starts two of them.

    python share.py zmoe --tag A --cases 64:uniform:256,1024:balanced:None --N 100 [--kw share_n=2,...]
    python share.py idle --tag B                      # no partner: process A runs alone

In the role zmoe the script makes N launches per case (M:routing:g[:bm]), alternating two inputs, with y
prefilled with NaN.  It reports:
  ok        launches whose y is bit-equal to the first y of the same input (the first is checked against PyTorch)
  mism      launches with status 0 whose bits differ (a wrong output that nothing reports), with n_bad, NaN and rows
  retries   relaunches after a flag-wait deadline that the op did by itself (y is then correct)
  raised    calls that raised (a deadline that was not repaired, an illegal access, ...)
  ms        median and maximum wall time of a checked call
"""
import argparse
import os
import statistics
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))  # tests/kernel: the package `support`

p = argparse.ArgumentParser()
p.add_argument("role", choices=["zmoe", "idle"])
p.add_argument("--tag", default="A")
p.add_argument("--cases", default="64:uniform:256")
p.add_argument("--N", type=int, default=100)
p.add_argument("--kw", default="", help="ZMoeOp fields, e.g. fast,share_n=2")
p.add_argument("--zattr", default="", help="ZMoe class attributes, e.g. xlock=1")
p.add_argument("--check", default="1", help="1: checked calls; 0: check=False + finish() per call; q: 20 unchecked launches queued, then finish() (the suites' soak)")
p.add_argument("--wait", default="", help="file to wait for before the measured loop (the partner's ready mark)")
p.add_argument("--ready", default="", help="file to create when this process is in its loop")
p.add_argument("--stop", default="", help="file that process A creates when it is done")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--wd", default="fp4", choices=["fp4", "bf16"], help="zmoe role: weight datatype of the op")
a = p.parse_args()
T = a.tag


def say(*s):
    print(f"[{T}]", *s, flush=True)


def mark(path):
    if path:
        open(path, "w").write("1")


def wait_for(path, secs=600):
    t0 = time.time()
    while path and not os.path.exists(path) and time.time() - t0 < secs:
        time.sleep(0.05)


def val(v):
    return True if v == "" else None if v == "None" else float(v) if "." in v else int(v)


if a.role == "idle":
    mark(a.ready)
    sys.exit(0)

if a.role == "zmoe":
    from support import inputs
    from zmoe.kernel import zmoe as ZK
    from zmoe.kernel.op import ZMoeOp

    kw = {}
    for f in filter(None, a.kw.split(",")):
        k, _, v = f.partition("=")
        kw[k] = val(v)
    for f in filter(None, a.zattr.split(",")):
        k, _, v = f.partition("=")
        assert hasattr(ZK.ZMoe, k), k
        setattr(ZK.ZMoe, k, val(v))
    if a.wd == "bf16":
        W = inputs.make_weights("dsv3", "bf16", False, a.seed)
        op = ZMoeOp(H=W.H, I=W.I, E=W.E, K=W.K, w_dtype="bf16", Wg=W.Wg, Wu=W.Wu, W2=W.W2, **kw)
    else:
        W = inputs.make_weights("dsv3", "mxfp4", False, a.seed)
        pk = inputs.preshuffle_mxfp4(W)
        op = ZMoeOp(H=W.H, I=W.I, E=W.E, K=W.K, w_dtype="fp4", packed=pk, **kw)
    cases = []
    for c in a.cases.split(","):
        f = c.split(":")
        M, routing, g = int(f[0]), f[1].replace("+", ":"), None if f[2] == "None" else int(f[2])
        bm = int(f[3]) if len(f) > 3 else None
        ins = [inputs.make_inputs(M, routing, W, a.seed + 10 + s) for s in (0, 1)]
        ys = []
        for k in (0, 1):  # the first y of each input: checked against PyTorch below
            y = torch.full((M, W.H), float("nan"), dtype=torch.bfloat16, device="cuda")
            op(ins[k].x, ins[k].topk_ids, ins[k].topk_w, g=g, y=y, bm=bm)
            torch.cuda.synchronize()
            ys.append(y)
        cases.append((c, M, g, bm, ins, ys))
    refs = {}
    for c, M, g, bm, ins, ys in cases:
        for k in (0, 1):
            refs[(c, k)] = inputs.compare(ys[k], ins[k].reference())["n_bad"]
        say(f"warm {c}: build BM {op.tile_height(M) if bm is None else bm}, first y n_bad {[refs[(c, 0)], refs[(c, 1)]]} retries {op.retries}")
    mark(a.ready)
    wait_for(a.wait)
    tot = dict(launch=0, ok=0, mism=0, raised=0)
    r0 = op.retries
    for c, M, g, bm, ins, ys in cases:
        ok = mism = raised = 0
        r1, ts, det = op.retries, [], []
        for it in range(0, a.N if a.check == "q" else 0, 20):  # the suites' soak: 20 unchecked launches back to back, then finish()
            yq = [torch.full((M, W.H), float("nan"), dtype=torch.bfloat16, device="cuda") for _ in range(20)]
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            try:
                for j in range(20):
                    op(ins[j & 1].x, ins[j & 1].topk_ids, ins[j & 1].topk_w, g=g, y=yq[j], bm=bm, check=False)
                op.finish()
                torch.cuda.synchronize()
            except RuntimeError as e:
                raised += 1
                det.append(f"batch {it}: RAISED {type(e).__name__}: {str(e).splitlines()[0][:150]}")
                if "illegal" in str(e).lower():
                    say(f"case {c}: ILLEGAL ACCESS in batch {it}; this process cannot continue")
                    say(f"TOTAL launches {tot['launch'] + it} FATAL illegal-access")
                    mark(a.stop)
                    os._exit(7)
                for b in op._ops.values():
                    if b.flags is not None:
                        torch.cuda.synchronize()
                        b.flags[0] = 0
                        b._pending = 0
                continue
            ts.append((time.perf_counter() - t0) / 20)
            for j in range(20):
                if torch.equal(yq[j].view(torch.int16), ys[j & 1].view(torch.int16)):
                    ok += 1
                else:
                    mism += 1
                    d = yq[j].view(torch.int16) != ys[j & 1].view(torch.int16)
                    m = inputs.compare(yq[j], ins[j & 1].reference())
                    if len(det) < 6:
                        rows = d.any(1).nonzero().flatten()
                        cols = d.any(0).nonzero().flatten()
                        det.append(f"batch {it} launch {j}: MISMATCH status 0: {int(d.sum())} elements in {rows.numel()} rows (first {rows[:6].tolist()}), cols {cols.numel()} "
                                   f"[{int(cols.min())}..{int(cols.max())}], NaN {int(torch.isnan(yq[j].float()).sum())}, n_bad {m['n_bad']} (first y {refs[(c, j & 1)]}), max_abs {m['max_abs']:.3g}")
        for it in range(0 if a.check == "q" else a.N):
            k = it & 1
            y = torch.full((M, W.H), float("nan"), dtype=torch.bfloat16, device="cuda")
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            try:
                if a.check == "1":
                    op(ins[k].x, ins[k].topk_ids, ins[k].topk_w, g=g, y=y, bm=bm)
                else:
                    op(ins[k].x, ins[k].topk_ids, ins[k].topk_w, g=g, y=y, bm=bm, check=False)
                    op.finish()
                torch.cuda.synchronize()
            except RuntimeError as e:
                raised += 1
                det.append(f"it {it}: RAISED {type(e).__name__}: {str(e).splitlines()[0][:150]}")
                if "illegal" in str(e).lower():
                    say(f"case {c}: ILLEGAL ACCESS at launch {it}; this process cannot continue")
                    for d in det[-3:]:
                        say("   ", d)
                    say(f"TOTAL launches {tot['launch'] + it} FATAL illegal-access")
                    mark(a.stop)
                    os._exit(7)
                for b in op._ops.values():  # clear the sticky status word so the next call starts clean
                    if b.flags is not None:
                        torch.cuda.synchronize()
                        b.flags[0] = 0
                        b._pending = 0
                continue
            ts.append(time.perf_counter() - t0)
            if torch.equal(y.view(torch.int16), ys[k].view(torch.int16)):
                ok += 1
            else:
                mism += 1
                d = y.view(torch.int16) != ys[k].view(torch.int16)
                m = inputs.compare(y, ins[k].reference())
                if len(det) < 6:
                    rows = d.any(1).nonzero().flatten()
                    cols = d.any(0).nonzero().flatten()
                    det.append(f"it {it}: MISMATCH status 0: {int(d.sum())} elements in {rows.numel()} rows (first {rows[:6].tolist()}), cols {cols.numel()} "
                               f"[{int(cols.min())}..{int(cols.max())}], NaN {int(torch.isnan(y.float()).sum())}, n_bad {m['n_bad']} (first y {refs[(c, k)]}), max_abs {m['max_abs']:.3g}")
        tsm = sorted(ts) or [0.0]
        say(f"case {c}: launches {a.N} ok {ok} mism {mism} raised {raised} retries {op.retries - r1} | ms med {1e3 * statistics.median(tsm):.3f} p90 {1e3 * tsm[int(0.9 * (len(tsm) - 1))]:.3f} max {1e3 * tsm[-1]:.3f}")
        for d in det[:8]:
            say("   ", d)
        tot["launch"] += a.N
        tot["ok"] += ok
        tot["mism"] += mism
        tot["raised"] += raised
    say(f"TOTAL launches {tot['launch']} ok {tot['ok']} mismatching {tot['mism']} raised {tot['raised']} retries {op.retries - r0} fallbacks {op.fallbacks}")
    if a.tag == "A":
        mark(a.stop)
    sys.exit(0)
