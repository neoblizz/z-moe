# Portions of this file follow FlyDSL's kernels/mega_moe_tp/common.py (github.com/ROCm/FlyDSL), which carries:
#   SPDX-License-Identifier: MIT
#   Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# The MIT permission notice is reproduced in THIRD-PARTY-NOTICES.md at the root of this repository.
"""This module provides per-workgroup in-kernel timestamps for Z-MoE (gfx950 / MI355X).

On the kernel side (inside a ``flyc.kernel`` body, 64-lane waves, any block size) it is used like this:

    from zmoe.kernel import ktime
    rs = ktime.rec_rsrc(kt_addr, g)            # kt_addr: fx.Int64 kernel argument
    ktime.ident(rs, wg, tid)                   # hw id (XCD / SE / SH / CU / SIMD / wave slot) + wg
    ktime.stamp(rs, wg, tid, ktime.T_START)    # s_memrealtime -> record
    ... work ...
    ktime.stamp(rs, wg, tid, ktime.T_WORK_END)
    ... reduction (wait + sum) ...
    ktime.stamp(rs, wg, tid, ktime.T_RED_END)

Only the thread with ``tid == 0`` (lane 0 of wave 0) stores.  Every other lane's store is redirected
past the end of the buffer resource and dropped by the hardware bounds check, so a stamp adds no
branch.  A stamp is ``s_memrealtime`` + 2 dword stores.  The read of the clock is an SMEM-class
instruction, so the compiler waits ``lgkmcnt(0)`` to consume it, which also drains pending LDS
traffic of that wave (do not stamp inside a hot loop).

On the host side it is used like this:

    kt = ktime.KTimeBuf(g)                      # zeroed int64 [g, 8] tensor on the GPU
    launch(..., kt.addr, ...)
    d = kt.decode()                             # numpy arrays, nanoseconds
    print(ktime.summarize(d))

A record is 64 bytes per workgroup (one 64 B line, and a 128 B L2 line is shared by 2 WGs) with this layout:
    +0  .. +47   six i64 stamps, ticks of the 100 MHz reference clock (10 ns), 0 = not written
    +48          HW_ID  (s_getreg HW_ID[31:0]): wave[3:0] simd[5:4] cu[11:8] sh[12] se[14:13]
    +52          XCC_ID (s_getreg XCC_ID[3:0])
    +56          workgroup id as seen by the kernel
    +60          MAGIC
The decoder puts the stamps of all XCDs on one time axis, assuming that they count the same reference clock.
A stamp costs about 50 ns when its value feeds a branch (serial clock read) and about 10-25 ns when
it is only stored.  Both costs were measured on the first system.
"""

from __future__ import annotations

import numpy as np

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl.expr import arith as _arith
from flydsl.expr import rocdl
from flydsl.expr.typing import T

REC_BYTES = 64
NSTAMP = 6
T_START, T_WORK_END, T_RED_END, T_AUX0, T_AUX1, T_AUX2 = range(NSTAMP)
MAGIC = 0x4B54494D  # "KTIM"
TICK_NS = 10.0  # s_memrealtime: 100 MHz reference clock
_OOB = 0x7FFFFFF0


def _imm(v):
    return _arith.unwrap(_arith.constant(int(v), type=T.i32))


def _attr(v):
    return ir.IntegerAttr.get(ir.IntegerType.get_signless(32), int(v))


def _u(v):
    return v.ir_value() if hasattr(v, "ir_value") else v


# ---------------------------------------------------------------- kernel side
def now():
    """s_memrealtime: i64 tick count of the 100 MHz reference clock (wave-uniform, SGPR)."""
    return fx.Int64(_llvm.call_intrinsic(T.i64, "llvm.amdgcn.s.memrealtime", [], [], []))


def _getreg(reg_id, size, offset=0):
    return fx.Int32(
        _llvm.call_intrinsic(T.i32, "llvm.amdgcn.s.getreg", [_imm(reg_id | (offset << 6) | ((size - 1) << 11))], [], [])
    )


def hw_id():
    """HW_ID register: wave[3:0] simd[5:4] cu[11:8] sh[12] se[14:13] (decode with ``decode_hw``)."""
    return _getreg(4, 32)


def xcc_id():
    """XCC_ID register, bits [3:0]: the physical XCD this wave runs on (0..7)."""
    return _getreg(20, 4)


def rec_rsrc(addr, nrec):
    """Buffer resource over ``nrec`` 64-byte records at raw address ``addr`` (fx.Int64)."""
    p = fx.inttoptr(fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4), fx.Int64(addr))
    size = fx.Int64(nrec) * fx.Int64(REC_BYTES)
    return rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(p, num_records_bytes=size))


def _st(rs, val, lane0, off):
    voff = lane0.select(fx.Int32(off), fx.Int32(_OOB))
    rocdl.raw_ptr_buffer_store(_u(fx.Int32(val)), rs, _u(voff), _u(fx.Int32(0)), aux=_attr(0))


def put(rs, wg, tid, slot, t):
    """Only thread 0 stores tick value ``t`` (fx.Int64) into stamp ``slot`` of workgroup ``wg``."""
    lane0 = fx.Int32(tid) == fx.Int32(0)
    base = fx.Int32(wg) * fx.Int32(REC_BYTES) + fx.Int32(slot) * fx.Int32(8)
    t = fx.Int64(t)
    _st(rs, fx.Int32(t & fx.Int64(0xFFFFFFFF)), lane0, base)
    _st(rs, fx.Int32(t >> 32), lane0, base + fx.Int32(4))


def stamp(rs, wg, tid, slot):
    """Read the clock, record it and return the tick value (fx.Int64) for in-kernel use."""
    t = now()
    put(rs, wg, tid, slot, t)
    return t


def ident(rs, wg, tid):
    """Record where this workgroup runs: HW_ID, XCC_ID, wg, MAGIC."""
    lane0 = fx.Int32(tid) == fx.Int32(0)
    base = fx.Int32(wg) * fx.Int32(REC_BYTES)
    _st(rs, hw_id(), lane0, base + fx.Int32(48))
    _st(rs, xcc_id(), lane0, base + fx.Int32(52))
    _st(rs, fx.Int32(wg), lane0, base + fx.Int32(56))
    _st(rs, fx.Int32(MAGIC), lane0, base + fx.Int32(60))


# ------------------------------------------------------------------ host side
def decode_hw(hw):
    hw = np.asarray(hw).astype(np.int64)
    return {
        "wave": hw & 0xF,
        "simd": (hw >> 4) & 0x3,
        "cu": (hw >> 8) & 0xF,
        "sh": (hw >> 12) & 0x1,
        "se": (hw >> 13) & 0x3,
    }


class KTimeBuf:
    """Device buffer of ``g`` records.  ``addr`` is what the kernel takes, and ``decode()`` reads the
    records after a sync."""

    def __init__(self, g, device="cuda"):
        import torch

        self.g = int(g)
        self.tensor = torch.zeros(self.g, REC_BYTES // 8, dtype=torch.int64, device=device)

    @property
    def addr(self):
        return int(self.tensor.data_ptr())

    def clear(self):
        self.tensor.zero_()

    def decode(self):
        import torch

        torch.cuda.synchronize()
        return decode(self.tensor.cpu().numpy())

    def pieces(self, g):
        """With ZMoeConfig.kpass, the per-piece records behind the g workgroup records as int64 [pieces, 16] ticks
        (0 = not written).  Slot 15 is the end of the piece's gate / up passes, and slot p is the end of the epilogue
        of down pass p."""
        import torch

        torch.cuda.synchronize()
        raw = self.tensor.cpu().numpy().astype(np.int64)
        n = (raw.shape[0] - g) // 2
        return raw[g : g + 2 * n].reshape(n, 16)


def decode(raw):
    """raw: int64 [g, 8].
    Returns a dict of numpy arrays, with times in ns relative to the earliest start."""
    raw = np.asarray(raw).astype(np.int64)
    g = raw.shape[0]
    ticks = raw[:, :NSTAMP].copy()
    hw = raw[:, 6] & 0xFFFFFFFF
    xcc = (raw[:, 6] >> 32) & 0xFFFFFFFF
    wg = raw[:, 7] & 0xFFFFFFFF
    magic = (raw[:, 7] >> 32) & 0xFFFFFFFF
    valid = magic == MAGIC
    d = {"g": g, "ticks": ticks, "valid": valid, "wg": wg, "xcc": xcc, "hw": hw}
    d.update(decode_hw(hw))
    # physical CU key inside an XCD and device-wide
    d["cu_in_xcd"] = (d["se"] << 5) | (d["sh"] << 4) | d["cu"]
    d["cu_key"] = (xcc << 8) | d["cu_in_xcd"]
    written = ticks != 0
    t0 = ticks[:, T_START][valid & written[:, T_START]]
    origin = int(t0.min()) if t0.size else 0
    ns = np.where(written, (ticks - origin) * TICK_NS, np.nan)
    d["origin_tick"] = origin
    d["ns"] = ns
    d["start_ns"] = ns[:, T_START]
    d["busy_ns"] = ns[:, T_WORK_END] - ns[:, T_START]
    d["red_ns"] = ns[:, T_RED_END] - ns[:, T_WORK_END]
    d["total_ns"] = ns[:, T_RED_END] - ns[:, T_START]
    return d


def _stats(x):
    x = np.asarray(x, dtype=np.float64)
    x = x[~np.isnan(x)]
    if x.size == 0:
        return None
    med = float(np.median(x))
    return {
        "n": int(x.size),
        "min": float(x.min()),
        "med": med,
        "mean": float(x.mean()),
        "max": float(x.max()),
        "spread_pct": float((x.max() - x.min()) / med * 100.0) if med > 0 else float("nan"),
        "cv_pct": float(x.std() / x.mean() * 100.0) if x.mean() > 0 else float("nan"),
    }


def resident(d, t_end=T_WORK_END):
    """Peak number of simultaneously resident workgroups per CU and per XCD, from the
    [start, stamp t_end] intervals.  Returns (per_cu: {cu_key: peak}, per_xcd: {xcd: peak})."""

    def peak(idx):
        ev = []
        for i in idx:
            a, b = d["ns"][i, T_START], d["ns"][i, t_end]
            if np.isnan(a) or np.isnan(b):
                continue
            ev.append((a, 1))
            ev.append((b, -1))
        ev.sort(key=lambda e: (e[0], e[1]))
        cur = best = 0
        for _, s in ev:
            cur += s
            best = max(best, cur)
        return best

    v = np.nonzero(d["valid"])[0]
    per_cu = {int(k): peak(v[d["cu_key"][v] == k]) for k in np.unique(d["cu_key"][v])}
    per_xcd = {int(k): peak(v[d["xcc"][v] == k]) for k in np.unique(d["xcc"][v])}
    return per_cu, per_xcd


def summarize(d, label=""):
    """One text block: counts, start skew, busy / reduction / total spread, XCD and CU usage."""
    v = d["valid"]
    out = [f"ktime {label}: g={d['g']} recorded={int(v.sum())}"]
    for name, key in (("start", "start_ns"), ("busy", "busy_ns"), ("reduce", "red_ns"), ("total", "total_ns")):
        s = _stats(d[key][v])
        if s is None:
            continue
        out.append(
            f"  {name:<6} n={s['n']:<5} min={s['min']:.0f} med={s['med']:.0f} mean={s['mean']:.0f} max={s['max']:.0f} ns"
            f"  (max-min)/med={s['spread_pct']:.2f}%  cv={s['cv_pct']:.2f}%"
        )
    if v.any():
        xs, xn = np.unique(d["xcc"][v], return_counts=True)
        out.append("  WGs per XCD: " + " ".join(f"{int(a)}:{int(b)}" for a, b in zip(xs, xn)))
        cus, cn = np.unique(d["cu_key"][v], return_counts=True)
        out.append(f"  distinct CUs used: {len(cus)}  WGs per CU min/max: {int(cn.min())}/{int(cn.max())}")
        per_cu, per_xcd = resident(d)
        out.append(
            f"  peak resident WGs per CU: max={max(per_cu.values())} (CUs with >1: {sum(1 for x in per_cu.values() if x > 1)})"
            f"  per XCD: " + " ".join(f"{k}:{n}" for k, n in sorted(per_xcd.items()))
        )
    return "\n".join(out)
