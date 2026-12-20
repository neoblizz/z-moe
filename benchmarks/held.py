#!/usr/bin/env python3
"""This script measures the time of a call by held timing, in which every arm of a point runs alone and makes full
calls back to back in one shared arena, with A/A and the baseline.

The script reports the time of a call and the ratios between arms. An arm is one configuration of the kernel. By
default the arms are the default build and the fast variant. The option --aa adds a second copy of the first arm,
and --baseline adds FlyDSL's `moe_2stage_a16wmix` at its best configuration for the point (see baseline.py). Every
speed number of this repository is a held timing. The table of record leaves five holds out, as
docs/06-experiments.md describes, whereas this script reports every hold it times.

During a hold an arm runs alone. It makes full calls back to back for --secs seconds on rotated draws (8 draws on
two weight sets), and the statistics are taken over the last 60 % of the hold. The arms follow each other, --rounds
times, in rotated order. Each point starts with one hold whose times are not used.

The arena is the first allocation of the run, one block of --arena-gib GiB. The weights, x, y and the work buffers
of every kernel are views of it. All arms work in the same bytes, with one region for the work buffers, one y, and
the same weights and inputs. An arm that takes the region over makes its buffers again and runs one call outside
the hold. The baseline keeps buffers of its own in the arena.

A line of the output gives the time per call in us (mean over the rounds of the median of a hold, with p10 and
p90) and the mean per call. It then gives the ratios to the first arm, to the preceding arm when --pairs is given,
and to the baseline. Every ratio is given by median and by mean. The draws of a point differ in work, so the mean
decides. A line whose p90 is more than 1.05 times its median, or whose median is more than 1.05 times its p10,
says so. The A/A ratio is the resolution of the run, so a ratio nearer to 1 than that is not an effect.

In sync mode the script waits for the device after every call. In queued mode it issues bursts of 58 unchecked
calls and one finish(), and reports the time per call.

The script needs one MI355X with nothing else on it (the arena takes 64 GiB of its memory unless --arena-gib says
otherwise), FlyDSL, and the routing trace for points with replayed routing (--trace FILE or ZMOE_ROUTING_TRACE).
A run takes 9 minutes for three points with three arms and the baseline. A point takes 2 to 3 minutes, and half of
that time is spent in holds.

    python benchmarks/held.py --points showcase,m64dec,m1024real --baseline --aa --trace routing_trace.npz
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.dirname(HERE), HERE]  # the checkout (for `import zmoe` without an install) and this directory

from points import point, points  # noqa: E402

T0 = time.time()
MiB = 1 << 20
DIFFER = " [draws differ: read the mean]"  # p90 / median, or median / p10, of an arm above 1.05
BUFFERS = ("sorted_ids", "sorted_w", "sorted_e", "num_valid", "rmeta", "ws", "hs", "flags")  # the work buffers of a build, in the order the kernel keeps their addresses
ARM_NAMES = {"": "default", "fast=True": "fast"}


def log(*a):
    print(f"[{time.time() - T0:7.1f} s]", *a, file=sys.stderr, flush=True)


# --------------------------------------------------------------------------------------------------------- a hold
def held(fn, secs, per=1, settle=0.4, pos=None, draws=0):
    """Run fn back to back for `secs` seconds, waiting for the device after each one, and take the statistics
    over the part after `settle` of the hold. per: calls per fn (a burst). pos(): calls made so far, for the
    mean per draw. Returns us per call (med, p10, p90, mean)."""
    import numpy as np
    import torch

    sync = torch.cuda.synchronize
    sync()
    t_start, ts = time.time(), []
    te = t_start + secs
    while time.time() < te:
        k = pos() if pos is not None else 0
        t0 = time.perf_counter_ns()
        fn()
        sync()
        t1 = time.perf_counter_ns()
        ts.append((time.time(), (t1 - t0) / 1e3, k))
    t_end = time.time()
    w0 = t_start + settle * (t_end - t_start)
    us = np.array([u for t, u, _ in ts if t >= w0]) / per
    res = dict(calls=len(ts) * per, n=len(us) * per, med=float(np.median(us)), p10=float(np.percentile(us, 10)), p90=float(np.percentile(us, 90)),
               mean=float(us.mean()), duty=float(us.sum() * per / 1e6 / (t_end - w0)))  # fmt: skip
    if pos is not None and draws > 1 and per == 1:
        kd = np.array([k for t, u, k in ts if t >= w0]) % draws
        res["draw"] = [float(us[kd == d].mean()) if (kd == d).any() else float("nan") for d in range(draws)]
    return res


def fmt_hold(h):
    s = f"{h['med']:8.1f} us (p10 {h['p10']:.1f} p90 {h['p90']:.1f}) mean {h['mean']:.1f} us n {h['n']} duty {100 * h['duty']:.0f} %"
    if "draw" in h:
        s += " | mean us by draw " + " ".join(f"{v:.0f}" for v in h["draw"])
    return s


# ----------------------------------------------------------------------------------------------------------- arms
class Arena:
    """One block of device memory that is the first allocation of the run. The weights, x, y and the work buffers
    of every kernel are views of it, handed out in the order they are asked for and aligned to 2 MiB, and nothing
    is given back during a run. One region of it holds the work buffers of every arm. Each build's buffers are a
    prefix of the region, so all start at the same address. The region grows while the arms make their first call
    of a point."""

    def __init__(self, gib):
        import torch

        self.mem = torch.zeros(int(gib * (1 << 30)) // (2 * MiB) * (2 * MiB), dtype=torch.uint8, device="cuda")
        self.used, self.t, self.notes = 0, None, []

    def take(self, nbytes, dtype=None):
        """A view of nbytes of the block, as uint8 or as `dtype`."""
        if self.used + nbytes > self.mem.numel():
            sys.exit(f"held: the arena is full ({self.used >> 20} of {self.mem.numel() >> 20} MiB used, {-(-nbytes >> 20)} MiB more asked for): "
                     "give it more room with --arena-gib")  # fmt: skip
        v = self.mem[self.used : self.used + nbytes]
        self.used = (self.used + nbytes + 2 * MiB - 1) // (2 * MiB) * (2 * MiB)
        return v if dtype is None else v.view(dtype)

    def like(self, t, copy=True):
        """A tensor of t's shape and dtype in the block. It is a copy of t unless copy=False."""
        v = self.take(t.numel() * t.element_size(), t.dtype).view(t.shape)
        if copy:
            v.copy_(t)
        return v

    def region(self, nbytes):
        if self.t is None or nbytes > self.t.numel():
            self.t = self.take((nbytes + nbytes // 16 + 2 * MiB - 1) // (2 * MiB) * (2 * MiB))
        return self.t[:nbytes]


class Slot:
    """The alloc= of one arm's op. The build of the point gets the shared region, and any other build of this op
    (the fp32 twin of a half-size slab, a build of another height) gets buffers of its own in the arena."""

    def __init__(self, A, name):
        self.A, self.name, self.zb, self.expect, self.own = A, name, None, False, 0

    def __call__(self, nbytes):
        who = sys._getframe(1).f_locals.get("self")  # the build whose buffers are being made
        if (who is self.zb and who is not None) or (who is None and self.expect):
            self.expect = False
            return self.A.region(nbytes)
        self.own += 1
        self.A.notes.append(f"{self.name}: a second build of this arm ({getattr(getattr(who, 'cfg', None), 'BM', '?')} rows a tile) needs "
                            f"{nbytes >> 20} MiB of work buffers: they are its own, not the shared region")  # fmt: skip
        return self.A.take(nbytes)


class Arm:
    """The kernel's op with one configuration. The weight set is rotated on the build the op chose for the point.
    All arms work in one Arena and write one y, and take() makes this one the holder of the region. The class reads
    and sets attributes of the op's builds that are not part of the op's interface (_cap, _wptr, _bptr)."""

    side = "z"
    holder = None  # the arm whose state is in the region

    def __init__(self, name, cfg, kw, sets, A):
        from zmoe import backend

        W = sets[0][0]
        self.name, self.cfg, self.A = name, cfg, A
        self.slot = Slot(A, name)
        self.op = backend.kernel_op(W.H, W.I, W.E, W.K, packed=sets[0][1], alloc=self.slot, config=kw)
        self.ptrs = [tuple(t.data_ptr() for t in p) for _, p in sets]
        self.out = self.zb = self.ref = None
        self.remade = 0

    def prep(self, M, out):
        self.out = out
        self.bm = self.op.tile_height(M)
        was = self.zb
        self.zb = self.op.build_for(M)
        if was is not None and was is not self.zb and getattr(was, "_cap", None) is not None:
            # The build of the previous point has no buffers from here on. Its tensors are views of the shared
            # region, where the build of this point lays out its own, and the op reads the status word of every
            # build that has flags: without this it would read slab bytes as a status.
            was._cap = was.flags = None
        self.slot.zb = self.zb

    def take(self, draw):
        """This arm becomes the holder of the region. Its build makes its buffers again there, as in a new op, and
        runs one call outside any hold. An arm is never launched on tables another one wrote."""
        import torch

        if Arm.holder is self:
            return
        torch.cuda.synchronize()
        if Arm.holder is not None:
            Arm.holder.op.finish()  # nothing of the previous holder is in flight
            torch.cuda.synchronize()
        Arm.holder = self
        self.zb._cap = None
        self.slot.expect = True
        self.call(*draw)
        torch.cuda.synchronize()
        if self.slot.expect or self.zb._cap is None:
            raise RuntimeError(f"{self.name}: the build did not make its buffers again when it took the shared arena over")
        self.remade += 1

    def where(self):
        """(buffer name -> address, bytes of this arm's arena, address of its arena)."""
        zb, d = self.zb, {"y": self.out.data_ptr()}
        d.update(zip(BUFFERS, zb._bptr))
        for n in ("ps", "pc", "lws"):
            if getattr(zb, n, None) is not None:
                d[n] = getattr(zb, n).data_ptr()
        ar = getattr(zb, "arena", None)
        return d, (ar.numel() if ar is not None else 0), (ar.data_ptr() if ar is not None else 0)

    def call(self, inp, ws):
        self.zb._wptr = self.ptrs[ws]
        self.op(inp.x, inp.topk_ids, inp.topk_weights, y=self.out)

    def launch(self, inp, ws):
        self.zb._wptr = self.ptrs[ws]
        self.op(inp.x, inp.topk_ids, inp.topk_weights, y=self.out, check=False)

    def finish(self):
        self.op.finish()

    def bad(self):
        return self.op.status() != 0

    def release(self):
        self.out = self.ref = None


# ------------------------------------------------------------------------------------------------------------ run
def run(a):
    import numpy as np
    import torch

    import baseline
    from zmoe import backend, workloads

    ok, why = backend.kernel_available()
    if not ok:
        sys.exit(f"held: the kernel cannot run here: {why}")
    arms = [(c, eval(f"dict({c})", {})) for c in (a.arm or ["", "fast=True"])]  # noqa: S307  (the caller's own keyword arguments)
    labs = []
    for c, _ in arms:
        n = ARM_NAMES.get(c.replace(" ", ""), c.replace(" ", ""))
        labs.append(n if n not in labs else f"{n}#{len(labs) + 1}")
    if a.aa:  # the first arm once more: one more op instance, the last arm
        arms.append(arms[0])
        labs.append(labs[0] + "~aa")
    names = points(a.points)
    t = time.time()
    arena = Arena(a.arena_gib)  # the first allocation of the process
    sets = []
    for s in range(2):  # two weight sets
        W = workloads.make_weights("dsv3", "mxfp4", False, s)
        packed = W.packed()
        W.gate_up_codes = W.gate_up_scales = W.down_codes = W.down_scales = None
        sets.append((W, tuple(arena.like(x) for x in packed)))
        del packed
        torch.cuda.empty_cache()
    zs = [Arm(n, c, kw, sets, arena) for n, (c, kw) in zip(labs, arms)]
    aa, summary, records = [], [], []

    def say(s):
        print(s, flush=True)
        log("== " + s)
        summary.append(s)

    modes = ["sync", "queued"] if a.mode == "both" else [a.mode]
    log(f"arena of {arena.mem.numel() / (1 << 30):g} GiB: the two weight sets, then per point x, one y and one region of work buffers for all {len(zs)} arms; "
        f"setup {time.time() - t:.0f} s")  # fmt: skip
    sync = torch.cuda.synchronize
    for nme in names:
        M, routing = point(nme)
        H = sets[0][0].H
        draws = [(workloads.make_inputs(M, routing, sets[d % 2][0], a.seed0 + d, trace=a.trace), d % 2) for d in range(a.draws)]
        for inp, _ in draws:
            inp.x = arena.like(inp.x)
        y = arena.take(M * H * 2, torch.bfloat16).view(M, H).fill_(float("nan"))  # one y for every arm
        for v in zs:
            v.prep(M, y)
        bl = []
        for s in baseline.candidates(M) if a.baseline else []:
            b = baseline.Baseline(s, sets, arena)
            b.name, b.cfg = "baseline:" + s, s
            b.prep(M)
            bl.append(b)
        vs = zs + bl
        for v in vs:  # first calls: the kernels compile here and the region grows to the largest build
            v.take(draws[0])
            for d in range(a.draws):
                v.call(*draws[d])
                sync()
            if v.bad():
                raise RuntimeError(f"{nme}: arm {v.name} returned status {v.op.status()}")
            if v.side == "z":  # its y of draw 0, to compare with after the holds
                v.call(*draws[0])
                sync()
                v.ref = y.cpu().view(torch.int16).clone()
        place = {}  # where the buffers of each arm are once all of them are in the final region
        for v in zs:
            v.take(draws[0])
            place[v.name] = v.where()
        w0, n0, b0 = place[zs[0].name]
        diff = []
        for v in zs:
            w, n, b = place[v.name]
            log(f"arena {nme} {v.name}: {n >> 20} MiB; offsets: " + " ".join(f"{k} {(p - b) / MiB:.0f}M" for k, p in sorted(w.items(), key=lambda kv: kv[1])))
            d = [k for k in sorted(set(w) | set(w0)) if w.get(k) != w0.get(k)]
            if d or b != b0:
                diff.append(f"{v.name}: {', '.join(d) or 'the base'}" + (f" (its arena {n >> 20} MiB, {zs[0].name} {n0 >> 20} MiB)" if n != n0 else ""))
        if len(zs) > 1:
            say(f"{nme:9s} arena  " + (f"all {len(zs)} arms use the same work buffers ({n0 >> 20} MiB) and the same y at the same addresses" if not diff
                else f"one region and one y for {len(zs)} arms, from the same base; at other addresses than in {zs[0].name}: " + "; ".join(diff)))  # fmt: skip
        cw = [0]

        def warm(v=zs[0], cw=cw, draws=draws):
            v.call(*draws[cw[0] % a.draws])
            cw[0] += 1

        zs[0].take(draws[0])  # the first hold of a point: its times are not used
        log(f"{nme} first hold (not used) {zs[0].name:17s} {fmt_hold(held(warm, a.secs))}")
        for mode in modes:
            per = a.burst if mode == "queued" else 1
            res = {v.name: [] for v in vs}

            def hold_one(v, r, per=per, mode=mode, draws=draws, nme=nme, place=place):
                cnt = [0]

                def fn():
                    if per == 1:
                        v.call(*draws[cnt[0] % a.draws])
                        cnt[0] += 1
                        return
                    for _ in range(per):
                        v.launch(*draws[cnt[0] % a.draws])
                        cnt[0] += 1
                    v.finish()

                v.take(draws[0])
                h = held(fn, a.secs, per, pos=lambda: cnt[0], draws=a.draws)
                log(f"{nme} {mode} round {r} {v.name:24s} {fmt_hold(h)}")
                if v.bad():  # the status word is in the shared region: read it before the next arm takes it
                    raise RuntimeError(f"{nme}: arm {v.name} returned status {v.op.status()} in a hold")
                if v.side == "z" and v.where() != place[v.name]:
                    place[v.name] = v.where()
                    arena.notes.append(f"{v.name}: its buffers moved during {mode} round {r} (the build made larger ones)")
                return h

            for r in range(a.rounds):
                for j in range(len(vs)):
                    v = vs[(j + r) % len(vs)]
                    res[v.name].append(hold_one(v, r))

            def stat(v, res=res):
                hs = res[v.name]
                o = dict(us=float(np.mean([h["med"] for h in hs])), p10=float(np.mean([h["p10"] for h in hs])), p90=float(np.mean([h["p90"] for h in hs])),
                         rounds=[h["med"] for h in hs], mean=float(np.mean([h["mean"] for h in hs])), mrounds=[h["mean"] for h in hs])  # fmt: skip
                o["differ"] = o["p90"] > 1.05 * o["us"] or o["us"] > 1.05 * o["p10"]  # the median is one draw's time
                return o

            def both(o, ref, mref=None):
                """The text of a ratio, by median and then by mean (against mref when given), and its record."""
                mref = mref or ref
                rr = [x / y for x, y in zip(o["rounds"], ref["rounds"])]
                mm = [x / y for x, y in zip(o["mrounds"], mref["mrounds"])]
                r, m = o["us"] / ref["us"], float(np.mean(mm))
                txt = f"{r:.4f} ({min(rr):.4f}-{max(rr):.4f}) by mean {m:.4f} ({min(mm):.4f}-{max(mm):.4f})"
                return txt, (r, min(rr), max(rr), m, min(mm), max(mm)), dict(ratio=round(r, 4), ratio_rounds=[round(x, 4) for x in rr],
                                                                              mean_ratio=round(m, 4), mean_ratio_rounds=[round(x, 4) for x in mm])  # fmt: skip

            def cells(o):
                return f"{o['us']:7.1f} us ({o['p10']:.1f}-{o['p90']:.1f}) mean {o['mean']:.1f} us"

            def rec(o, **more):
                d = dict(point=nme, mode=mode, us=round(o["us"], 1), p10=round(o["p10"], 1), p90=round(o["p90"], 1), us_rounds=[round(x, 1) for x in o["rounds"]],
                         mean_us=round(o["mean"], 1), mean_rounds=[round(x, 1) for x in o["mrounds"]], draws_differ=bool(o["differ"]), **more)  # fmt: skip
                records.append(d)
                return d

            st = {v.name: stat(v) for v in vs}
            first = st[zs[0].name]
            base = min(bl, key=lambda v: st[v.name]["us"], default=None)
            basem = min(bl, key=lambda v: st[v.name]["mean"], default=None)  # the fastest by mean: the same one unless the draws differ
            head = f"{nme:9s} {mode:6s}"
            for k, v in enumerate(zs):
                o = st[v.name]
                s = f"{head} {v.name:14s} h{v.bm:<3d} {cells(o)}"
                d = rec(o, arm=v.name, config=v.cfg, tile_rows=v.bm)
                if k == 0:
                    s += " | first"
                else:
                    txt, six, led = both(o, first)
                    s += f" | / {zs[0].name} {txt}"
                    d["to_first"] = led
                    if a.aa and k == len(zs) - 1:
                        aa.append((nme, mode) + six)
                    elif a.pairs and k >= 2:
                        txt, _, led = both(o, st[zs[k - 1].name])
                        s += f" | / {zs[k - 1].name} {txt}"
                        d["to_previous"] = led
                if base is not None:
                    txt, _, led = both(o, st[base.name], st[basem.name])
                    s += f" | / baseline {txt}"
                    d["to_baseline"] = dict(led, baseline=base.cfg, baseline_by_mean=basem.cfg)
                say(s + DIFFER * o["differ"])
            if base is not None:
                o = st[base.name]
                say(f"{head} {'baseline':14s} {'':4s} {cells(o)} | {base.cfg}, the fastest of {len(bl)} candidates held"
                    + (f"; by mean the fastest is {basem.cfg}: mean {st[basem.name]['mean']:.1f} us (the `by mean` ratios are to it)" if basem is not base else "")
                    + DIFFER * o["differ"])  # fmt: skip
                rec(o, arm="baseline", config=base.cfg, by_mean_config=basem.cfg, by_mean_us=round(st[basem.name]["mean"], 1))
        for v in zs:  # y of every arm after the holds against its y before them: the region is shared
            v.take(draws[0])
            v.call(*draws[0])
            sync()
            if v.ref is not None and not torch.equal(y.cpu().view(torch.int16), v.ref):
                say(f"{nme:9s} NOTE   y of {v.name} after the holds is not bit-equal to its y before them (draw 0)")
            if v.bad():
                raise RuntimeError(f"{nme}: arm {v.name} returned status {v.op.status()} after the holds")
        for s in arena.notes:
            say(f"{nme:9s} NOTE   {s}")
        arena.notes.clear()
        Arm.holder = None
        for v in vs:
            v.release()
        del draws, vs, bl, y
        torch.cuda.empty_cache()
    say("; ".join(f"{v.name} = [{v.cfg or 'default'}]" for v in zs) + f"; held {a.secs:g} s x {a.rounds} rounds each, statistics over the last "
        f"60 % of a hold, {a.draws} rotated draws; us = mean over rounds of the median, mean = of the mean per call; ratios by median, then by mean (mean over "
        f"rounds of the ratio of means); one arena for all arms ({arena.used / (1 << 30):.1f} of {arena.mem.numel() / (1 << 30):g} GiB used; the region taken over "
        f"{'/'.join(str(v.remade) for v in zs)} times); retries {'/'.join(str(v.op.retries) for v in zs)}, fallbacks {'/'.join(str(v.op.fallbacks) for v in zs)}; "
        f"{time.time() - T0:.0f} s")  # fmt: skip
    if aa:
        worst = max(max(abs(lo - 1), abs(hi - 1)) for _, _, _, lo, hi, _, _, _ in aa)
        mworst = max(max(abs(lo - 1), abs(hi - 1)) for *_, lo, hi in aa)
        say(f"RESOLUTION of this run (A/A: {zs[0].name} held a second time, as one more instance in the same arena): "
            + ", ".join(f"{n} {m} {r:.4f} ({lo:.4f}-{hi:.4f}) by mean {mr:.4f} ({mlo:.4f}-{mhi:.4f})" for n, m, r, lo, hi, mr, mlo, mhi in aa)
            + f"; the worst round is {worst:.4f} from 1 (by mean {mworst:.4f}): a ratio nearer to 1 than that is not an effect")  # fmt: skip
    if a.json:
        with open(a.json, "w") as fh:
            json.dump(dict(records=records, summary=summary), fh, indent=1)
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], epilog="example:  python benchmarks/held.py --points showcase,m64dec --baseline --aa --trace routing_trace.npz")
    ap.add_argument("--points", required=True, help="point names, comma-separated: showcase, m<M>bal, m<M>uni, m<M>real, m<M>dec")
    ap.add_argument("--arm", action="append", default=None, metavar="KWARGS", help='an arm, as keyword arguments of the op ("" is the default build); repeat it; the first is the denominator (default: "" and "fast=True")')
    ap.add_argument("--baseline", action="store_true", help="also hold the baseline at each of its candidate configurations and give the ratios to the fastest")
    ap.add_argument("--aa", action="store_true", help="hold the first arm a second time: its ratio to the first hold is the resolution of the run")
    ap.add_argument("--pairs", action="store_true", help="also the ratio of each arm to the one before it")
    ap.add_argument("--mode", default="sync", choices=("sync", "queued", "both"))
    ap.add_argument("--secs", type=float, default=6.0, help="length of one hold; the statistics are over its last 60 %%")
    ap.add_argument("--rounds", type=int, default=2, help="holds per arm and point, in rotated order")
    ap.add_argument("--draws", type=int, default=8, help="rotated draws of routing and x per point, on two weight sets")
    ap.add_argument("--seed0", type=int, default=7000, help="seed of the first draw")
    ap.add_argument("--burst", type=int, default=58, help="calls per burst in mode queued")
    ap.add_argument("--arena-gib", type=float, default=64.0, help="size of the arena that holds the weights, x, y and the work buffers of every kernel, in GiB")
    ap.add_argument("--trace", default=None, metavar="FILE", help="the routing trace (default: the environment variable ZMOE_ROUTING_TRACE)")
    ap.add_argument("--json", default=None, metavar="FILE", help="also write the numbers to FILE")
    return run(ap.parse_args())


if __name__ == "__main__":
    sys.exit(main())
