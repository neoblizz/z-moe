# Portions of this file follow FlyDSL's kernels/mega_moe_tp/common.py (github.com/ROCm/FlyDSL), which carries:
#   SPDX-License-Identifier: MIT
#   Copyright (C) 2024-2026, Advanced Micro Devices, Inc. All rights reserved.
# The MIT permission notice is reproduced in THIRD-PARTY-NOTICES.md at the root of this repository.
"""This module defines the device helpers of the Z-MoE kernel.

The helpers provide raw buffer loads and stores with explicit cache-policy bits, access to LDS as one byte arena,
wave-uniform values and the 100 MHz clock.  The call forms are those of FlyDSL's own kernels
(kernels/mega_moe_tp/common.py in FlyDSL), and they are kept here so that the kernel does not import another
kernel's private module.  The module needs FlyDSL because the helpers call flydsl._mlir directly."""

from __future__ import annotations

import flydsl.expr as fx
from flydsl._mlir import ir
from flydsl._mlir.dialects import llvm as _llvm
from flydsl._mlir.dialects import rocdl as _rocdl
from flydsl.expr import Int32 as i32
from flydsl.expr import rocdl
from flydsl.expr.typing import T

AUX_NT = 2  # non-temporal: streaming loads
AUX_SC1 = 16  # device scope: a store with it is assumed visible to sc1 and non-temporal loads on every XCD (docs/03-the-kernel.md)
AUX_SYS = 1 | 16  # sc0 sc1
OOB = 0x7FFFFF00  # byte offset beyond every resource: a load returns 0, a store is dropped
TICKS_PER_S = 100_000_000  # s_memrealtime


def v4i():
    return T.vec(4, T.i32)


def v4f():
    return T.vec(4, T.f32)


def raw(v):
    return v.ir_value() if hasattr(v, "ir_value") else v


def _attr(v):
    return ir.IntegerAttr.get(ir.IntegerType.get_signless(32), int(v))


# ---- wave-uniform values (SGPR)
def uni(v):
    return i32(rocdl.readfirstlane(T.i32, i32(v)))


def uni64(v):
    v = fx.Int64(v)
    lo = uni(fx.Int32(v & fx.Int64(0xFFFFFFFF)))
    hi = uni(fx.Int32(v >> 32))
    return (fx.Int64(hi) << 32) | (fx.Int64(lo) & fx.Int64(0xFFFFFFFF))


# ---- global memory: buffer resource from a raw address (+ byte size: out-of-range offsets load 0 / drop stores)
def rsrc(addr, nbytes=None):
    size = None if nbytes is None else fx.Int64(uni(nbytes))
    ptr = fx.inttoptr(fx.PointerType.get(T.i32, fx.AddressSpace.Global, 4), fx.Int64(uni64(addr)))
    return rocdl.get_buffer_rsrc(rocdl.make_buffer_ptr(ptr, num_records_bytes=size))


def bld(rs, off, ty, aux=0):
    return rocdl.raw_ptr_buffer_load(ty, rs, i32(off), i32(0), aux=aux)


def bst(val, rs, off, aux=0, soff=0):
    """Store at byte offset off (per lane) + soff (wave-uniform).  soff is an SGPR operand of the
    instruction, so a constant per-store displacement costs no vector register."""
    rocdl.raw_ptr_buffer_store(raw(val), rs, raw(i32(off)), raw(i32(soff)), aux=_attr(aux))


def dma(rs, lds_addr, voff, soff=0, nbytes=16, aux=0, su=False):
    """Asynchronous load straight into LDS.  Lane l loads nbytes (16) from byte offset voff (per lane) + soff
    (wave-uniform) of the resource to LDS address lds_addr + nbytes * l (lds_addr wave-uniform).  The load is counted
    by vmcnt, and nothing may read the LDS block before an explicit s_waitcnt (the compiler does not track it).
    su: soff is made of wave-uniform values only and is passed as it is.  Otherwise it goes through readfirstlane, and
    the optimizer moves a constant added to it behind that call.  The add then sits in front of the load, behind the
    MFMA, wherever the source computed the offset."""
    p = fx.inttoptr(fx.PointerType.get(T.i8, fx.AddressSpace.Shared, 4), uni(lds_addr))
    _rocdl.raw_ptr_buffer_load_async_lds(rs, p.llvm_ptr, raw(i32(nbytes)), raw(i32(voff)), raw(i32(soff) if su else uni(soff)), raw(i32(0)), aux=_attr(aux))


def dpp(src, ctrl, old, bank_mask=0xF, row_mask=0xF):
    """One v_mov_b32_dpp (i32 per lane).  A wavefront is 4 rows of 16 lanes, and a row is 4 banks of 4 lanes.  In the
    rows / banks of the masks lane i takes `src` of the lane the control names (row_shr:k = 0x110 + k: lane i - k of
    its row; row_shl:k = 0x100 + k: lane i + k), and every other lane keeps `old`."""
    s = raw(i32(src))
    return i32(_rocdl.update_dpp(s.type, raw(i32(old)), s, ctrl, row_mask, bank_mask, False))


# ---- LDS: one byte arena addressed by computed offsets
def _lds_ptr(base, off, ty, align):
    if isinstance(ty, ir.VectorType):
        ty = ty.element_type
    return fx.inttoptr(fx.PointerType.get(ty, fx.AddressSpace.Shared, align), base + i32(off))


def lds_ld(base, off, ty=None, align=4):
    ty = T.i32 if ty is None else ty
    return fx.ptr_load(_lds_ptr(base, off, ty, align), result_type=ty)


def lds_st(base, off, val, align=4):
    v = raw(val)
    fx.ptr_store(v, _lds_ptr(base, off, v.type, align))


def wait_lgkm0():
    rocdl.s_waitcnt(lgkmcnt=0)


# ---- bf16 packing (two fp32 -> one i32 holding two bf16)
def _bf16_bits(f):
    bits = fx.Vector.from_elements([fx.Float32(f).to(fx.BFloat16)], fx.BFloat16).bitcast(fx.Int16)[0]
    return fx.Int32(bits) & 0xFFFF


def pack_bf16x2(a, b):
    return _bf16_bits(a) | (_bf16_bits(b) << i32(16))


# ---- hardware registers
def xcc_id():
    """XCC_ID[3:0]: the physical XCD this wavefront runs on."""
    return fx.Int32(_llvm.call_intrinsic(T.i32, "llvm.amdgcn.s.getreg", [raw(i32(20 | (3 << 11)))], [], []))


# ---- clock
def now():
    return fx.Int64(_llvm.call_intrinsic(T.i64, "llvm.amdgcn.s.memrealtime", [], [], []))
