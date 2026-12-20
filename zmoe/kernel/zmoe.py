"""Z-MoE: one work-centric (Stream-K style) kernel for the Mixture-of-Experts feed-forward layer on AMD MI355X.

    y_t = sum_e g_te * sum_{j<I} W2_e[:, j] * act(gate_e[j] . x_t) * (up_e[j] . x_t)

t is a token, e one of its K routed experts, g_te the routing weight, j one of the I intermediate neurons.  x and y
are bf16.  The weights are bf16, or MXFP4 converted to bf16 inside the kernel (ZMoeConfig.w_dtype = "fp4": the
preshuffled tensors of the baseline, FlyDSL's moe_2stage_a16wmix, are read as they are).  The sums are fp32.
Every neuron is a complete chain (two dot products over H, the activation, one column of the down projection) and
chains meet only in the addition into y_t.  The layer is therefore one line of units of work, cut into contiguous
ranges, one range per workgroup: one compute kernel, one launch, any grid size g, no atomics.

The objects (docs/02-the-idea.md):
  tile     (expert, a block of BM token rows routed to it); rows are sorted by expert, BM is the tile height
  unit     64 neurons of one tile, carrying gate / up, the activation and down; a tile has U = I / 64 units, a call
           T = tiles x U, and unit u is slice u % U of tile u // U (divmod: no search, no table)
  piece    the units [a, b) of one tile that one workgroup owns; rank w owns the units [cut[w], cut[w + 1])
  slab     the private fp32 partial output of a piece: the rows of its tile x H columns
  reducer  a workgroup that sums slabs into y at its end: the last R = min(g, CUS, 64 B lines of y) launch ids

The cut (docs/02-the-idea.md).  With g = None the kernel launches one workgroup per CU and picks those that work.
Where the grid rule aligns a call (grid_slices), every tile is cut into k equal slices, one workgroup each.
Otherwise a direct-plan call takes the equal-unit cut cut[w] = w T // ge in closed form, and a sorter-plan call the
cut by work (kernel/cut.py): the plan kernel lays the tiles on a cost line (the cost of a tile from its real 16-row
blocks), takes the ideal cut of every rank and snaps it to a tile boundary when that is nearer than a seam is
worth, because every extra piece costs a slab and a set of down passes.  A prefix sum and a scatter: no search.

The launches of a call:
  M <= 256  one.  The compute kernel plans by itself from the top-k ids (ZMoeConfig.direct_ok): the route plan
            gives every route a row (M <= BM, M K <= 256), the token plan takes up to 256 tokens.  No sorter, no
            plan launch, also under an expert mask (a bit per expert that the plan reads).
  M > 256   two.  The plan kernel zmoe_plan1 (compile_plan_tail(one=True): FlyDSL's sorter and the plan tail as
            one kernel, a workgroup per expert) sorts the rows by expert and writes the tiles and the cut; then the
            compute kernel.  Where that plan does not apply (ZMoeConfig.P1), the sorter's kernels and the plan tail
            are launches of their own.

What a workgroup does with a piece (docs/03-the-kernel.md).  One sweep function (make_sweep) serves both phases:
  G passes  (gate / up) h = act(X Wg^T) * (X Wu^T) for the piece's neurons, in passes of as many units as the
            accumulator registers hold (NFC / 2 at most), stored as bf16 to the workgroup's h scratch in global memory
  D passes  (down) all H output columns, reduction over the piece's neurons, left operand = h read back from the
            scratch; the fp32 result goes to the piece's slab, one store per element
A sweep streams the weights through a ring in the CU's local memory (LDS) with asynchronous loads LA K steps ahead
(a K step is one step along the reduction dimension) and stages its other operand (X or h) in LDS in 128-wide
chunks shared by the four wavefronts.  Only the 16-row blocks of a tile that hold real rows are computed (one
specialization of the sweeps per block count).  The MXFP4 sweeps place what is not an MFMA in the shadow of one
(ZMoeConfig.shadow).  The small pieces of decode calls have sweeps of their own (nla, g1x, dp1, dpu) with the same
loads and MFMAs per accumulator in the same order, hence the same bits of y.

The reduction (docs/03-the-kernel.md).  A worker stores a "done" flag with a plain sc1 store after its last slab
store has drained; a workgroup that is not a reducer exits there.  A reducer makes the routes of the first token
row of its share (nothing in them depends on the workers), polls the flags with plain sc1 loads, then sums the slab
rows of its share of the 64 B output lines into y in fp32, a token's routes in slot order, and applies the routing
weight.  In sorter-plan calls a piece also publishes the column groups it has stored, and the reducers sum those
before the piece ends (ZMoeConfig.frontier).  Waiting happens only here, at the end of a workgroup.

What the design assumes about the device (docs/03-the-kernel.md has the section of that name):
  (a) Launch ids go to the XCDs round-robin (launch id -> XCD is id % XCDS), and an XCD starts its launch ids in
      order.  R consecutive launch ids then put at most CUS / XCDS reducers on an XCD, so every worker has started
      before the reducers of its XCD can fill it: work never waits, only reducers wait, and a single launch cannot
      deadlock.
  (b) A store under sc1 is visible to sc1 and non-temporal loads on every XCD.
  (c) The wavefronts of a workgroup do not advance together once their CU holds other wavefronts: every LDS value
      that another wavefront reads or overwrites needs a barrier on both sides (ZMoeConfig.sr_sync; wskew delays
      wavefronts to test it).
  (d) An LDS read is complete only behind an explicit wait (s_waitcnt lgkmcnt): an asynchronous load into LDS issued
      before that wait can overtake it (ZMoeConfig.ring_sync, lds_sync).  zmoe/kernel/checks/ldschk.py checks on the
      final ISA of a build that no load into LDS is issued while a read of a ring slot, a scale word or a table is
      pending.
Next to another process, three errors gave a wrong y with status 0 before these rules were in the source: a race in
FlyDSL's sorter (kernel/sorter.py is the copy with one barrier more that the op plans with); (c) in the token plan,
whose row table was read from LDS after another wavefront's first load had overwritten it (12 - 20 wrong of 24000
launches next to the baseline); (d) in the bf16 sweeps, where a ring slot was refilled while its reads were in flight
(45 % of the launches a few bf16 ulp off).  Measured after the fixes, next to the baseline: 0 wrong of 350000 MXFP4
launches and of 218000 bf16 launches (every tile height, direct and sorter plans).

Precondition of the default build (share_n = 1): no other WAITING kernel is co-resident on the device.  Kernels
that do not wait (attention, GEMMs, the baseline) only make the launch slower.  Another Z-MoE launch can hold CUs
with waiting reducers and starve this one's workers.  The host class therefore (1) never lets the kernels of a call
(sorter, plan, compute) run next to the compute launch of another stream of this process (ZMoe._serialise); this
also keeps the plan valid: made next to a running kernel of another stream, a plan was wrong in some of the calls
(measured); and (2) gives the flag wait a deadline of 2 s: ZMoe.finish() then relaunches on the idle
device, or raises when the relaunches meet another process's launches again (measured: 0 - 0.6 % of the calls).
It never returns a partly written y.  ZMoeConfig.share_n = N has no deadline by construction for up to N
co-resident launches that all use it (measured: 0 in 39677 launches of two processes; three processes with
share_n = 2 do meet the deadline).

The modules of the kernel, with the chapter of docs/ that explains each part in brackets:
  config.py        constants, ZMoeConfig: the layouts of the buffers and of LDS; every switch of a build with its
                   default and what was measured [03-the-kernel.md; what stayed off: 07-what-did-not-work.md]; the
                   schedule: xcd_rank, unit_range, writers [02-the-idea.md]
  compute.py       compile_zmoe, the compute kernel: the direct plans, make_sweep, make_phases, the reducers
                   (make_tail) [03-the-kernel.md; where its time goes: 04-where-the-time-goes.md]; _pack_half, _widen2
                   (the half-size slab formats) [03-the-kernel.md]
  plan_kernels.py  compile_plan_tail, the plan kernels: the plan tail and zmoe_plan1 [02-the-idea.md];
                   compile_lock_sort, the sorter of lock-step row pieces, ZMoeConfig.lock_on [03-the-kernel.md]
  zmoe.py          this file, the host side: preshuffle_weights; cs_tables (channel exponents) [03-the-kernel.md];
                   compile_only, every kernel of a build without a launch, for the static checks [09-reproduce.md];
                   grid_slices, grid_rule, schedule, the host views of the cut: the device's arithmetic in Python
                   integers [02-the-idea.md]; class ZMoe, one build on the host: buffers, plan(), compute(), finish().
                   Callers use ZMoeOp in kernel/op.py or the torch module [05-using-it.md].
Every name of the other three modules can be imported from this one, as it could when the kernel was one file.
"""

from __future__ import annotations

import random
import time
from dataclasses import replace

import torch

import flydsl.compiler as flyc

from zmoe.kernel import compute, config, plan_kernels
from zmoe.kernel import cut as ZC
from zmoe.kernel import ktime
from zmoe.kernel import sorter as ZS
from zmoe.kernel.compute import (
    SLAB_INF, SLAB_LOW, _absbits, _bf16x8, _f16_bits, _pack_half, _q15_scale, _widen2, compile_zmoe,
)  # fmt: skip
from zmoe.kernel.config import (
    AUXF, AUXR, AUXS, AUXW, BIG, C, CS_FLOOR, CS_HDR, CS_SMAX, CS_WIN, CUT_HDR, CUT_OFF, DMAX, DPU_MARK, EARLY_OFF,
    FLAG_STRIDE, FR_CACHE, FR_ENT, FR_PCA, FR_PCB, LAX, LDS_LIMIT, P1_DUMP, P1_FAIL, P1_LDS, P1_MESH, P1_MMAX, P1_S1,
    P1_S1B, P1_S2, P1_STRIDE, P1_TMAX, P1_TN, P1_X, PACK_BYTES, PLAN_BYTES, PLAN_SLOT, PL_RP, PL_SR, PL_TE, SC_BT, SC_C,
    SC_C2, SC_DUMP, SC_END, SC_RP, SC_S1, SC_S2, SC_SR, SC_X, SHADOW_S1, TAG_VALUES, TW_SH, T_WAIT_END, ZMoeConfig,
    _LAX, cut_tw, fit_low_model, fit_split, fit_tiles, kb_gate, mask_words, unit_range, writers, xcd_rank,
)  # fmt: skip
from zmoe.kernel.plan_kernels import _COUNT3, _lock_count3, _lock_launcher, compile_lock_sort, compile_plan_tail

# PARTS names the modules that hold the rest of the kernel, in the order of their imports.  A tool that reads the
# source text of the kernel reads this module and those, and the guard (kernel/checks/guard.py) wraps the compile entry
# points in each of them.  __all__ names what this module defined when the kernel was one file, by the module that
# defines it now, and the two imported modules that callers reach through this one.
PARTS = (config, compute, plan_kernels)
__all__ = [
    # config.py defines these names.
    "AUXF", "AUXR", "AUXS", "AUXW", "BIG", "C", "CS_FLOOR", "CS_HDR", "CS_SMAX", "CS_WIN", "CUT_HDR", "CUT_OFF", "DMAX",
    "DPU_MARK", "EARLY_OFF", "FLAG_STRIDE", "FR_CACHE", "FR_ENT", "FR_PCA", "FR_PCB", "LAX", "LDS_LIMIT", "P1_DUMP",
    "P1_FAIL", "P1_LDS", "P1_MESH", "P1_MMAX", "P1_S1", "P1_S1B", "P1_S2", "P1_STRIDE", "P1_TMAX", "P1_TN", "P1_X",
    "PACK_BYTES", "PLAN_BYTES", "PLAN_SLOT", "PL_RP", "PL_SR", "PL_TE", "SC_BT", "SC_C", "SC_C2", "SC_DUMP", "SC_END",
    "SC_RP", "SC_S1", "SC_S2", "SC_SR", "SC_X", "SHADOW_S1", "TAG_VALUES", "TW_SH", "T_WAIT_END", "ZMoeConfig", "_LAX",
    "cut_tw", "fit_low_model", "fit_split", "fit_tiles", "kb_gate", "mask_words", "unit_range", "writers", "xcd_rank",
    # compute.py defines these names.
    "SLAB_INF", "SLAB_LOW", "_absbits", "_bf16x8", "_f16_bits", "_pack_half", "_q15_scale", "_widen2", "compile_zmoe",
    # plan_kernels.py defines these names.
    "_COUNT3", "_lock_count3", "_lock_launcher", "compile_lock_sort", "compile_plan_tail",
    # This module defines these names.
    "ARENA_ALIGN", "LOCK_PLACE", "STAMP_MAX", "ZMoe", "_BACKOFF_RNG", "_STREAMS", "_backoff_draw", "_cs_pass",
    "_current_stream", "_preshuffle", "_route_tensors", "_run", "arena_layout", "compile_only", "cs_channels",
    "cs_exponents", "cs_norms", "cs_scales", "cs_slots", "cs_tables", "grid_rule", "grid_slices", "pass_cut_share",
    "preshuffle_weights", "schedule", "schedule_cut",
    # Callers reach these two imported modules through this one.
    "ZC", "time",
]  # fmt: skip


# --------------------------------------------------------------------------------------------- host: weights
def _preshuffle(w):
    """[N, Kd] bf16 -> [N/16, Kd/32, 64 lanes, 8]: lane l = (q4 = l // 16, r = l % 16) holds row r of the
    16-row block and K sub-slice q4*8..+8 of the K32 step: one 16 B load per lane is one MFMA 16x16x32 operand."""
    n, kd = w.shape
    return w.view(n // 16, 16, kd // 32, 4, 8).permute(0, 2, 3, 1, 4).reshape(n // 16, kd // 32, 64, 8)


def preshuffle_weights(Wg, Wu, W2):
    """bf16 weights.  Wg, Wu [E, I, H]; W2 [E, H, I] -> w1 [E][gate|up][I/16][H/32][64][8], w2 [E][H/16][I/32][64][8]."""
    E, I, H = Wg.shape  # noqa: E741
    w1 = torch.empty((E, 2, I // 16, H // 32, 64, 8), dtype=torch.bfloat16, device=Wg.device)
    w2 = torch.empty((E, H // 16, I // 32, 64, 8), dtype=torch.bfloat16, device=Wg.device)
    for e in range(E):
        w1[e, 0] = _preshuffle(Wg[e])
        w1[e, 1] = _preshuffle(Wu[e])
        w2[e] = _preshuffle(W2[e])
    return w1, w2


# ---- channel scales of the q15 slab (ZMoeConfig.slab_cs): the tables and the fold, made once per set of weights
def cs_slots(v):
    """[E, H] per channel -> [E, H / 8, 8]: the channels of every q15 slot in the slot's order (four adjacent columns
    of the even 16-column block of a pair, then the same four of the odd block: see _pack_half)."""
    E, H = v.shape
    return v.reshape(E, H // 32, 2, 4, 4).permute(0, 1, 3, 2, 4).reshape(E, H // 8, 8)


def cs_channels(v):
    """The inverse of cs_slots: [E, H / 8, 8] -> [E, H]."""
    E, S, _ = v.shape
    return v.reshape(E, S // 4, 4, 2, 4).permute(0, 1, 3, 2, 4).reshape(E, S * 8)


def _cs_pass(n2, med2, s):
    """Exponents s [E, H] -> the smallest exponents >= s with which every slot is inside the window.
    A value of row c is stored with the step of its slot's largest scaled row and multiplied back by 2^s[c]: its
    error is 2^s[c] times that step.  That is harmless while the slot's largest scaled row is at most 2^CS_WIN times
    the LEVEL of c, level(c) = max(row norm, the expert's median row norm) 2^-s[c] (a row below the median takes the
    error of a median row: what plain q15 gives every row of weights of one scale).  So: lim = the smallest level of
    the slot's rows that are not zero; every row above 2^CS_WIN lim is scaled down by the next power of two to at most
    that.  One pass is enough: a row that was scaled lands in the upper half of the window, above lim: lim does not move.
    Norms squared, comparisons with powers of four: exact."""
    g, sg = cs_slots(n2), cs_slots(s)
    pos = g > 0
    inf = torch.full_like(g, float("inf"))
    lim = torch.where(pos, torch.ldexp(torch.maximum(g, med2[:, None, None]), -2 * sg), inf).amin(dim=2, keepdim=True)
    t = torch.ldexp(g, -2 * sg)
    add = torch.zeros(g.shape, dtype=torch.int32, device=g.device)
    for j in range(CS_SMAX):
        add += (pos & (t > lim * 4.0 ** (CS_WIN + j))).to(torch.int32)
    return cs_channels(sg + add)


def cs_exponents(n2):
    """Squared row norms of the down projection, [E, H] float64 -> (s [E, H], sl [H]) int32: the exponent of every
    (expert, channel) and the LAYER's exponent of every channel, s >= sl.
    Per expert alone the exponents are _cs_pass from zero: a row more than 8 x above its slot's smallest level goes
    down to 4 - 8 x of it; rows of one scale keep 0.  sl[c] = the largest of them over the experts (in the DeepSeek-V3
    checkpoint a channel that is large is large in every expert), which the reducers undo ONCE per output value;
    s = _cs_pass from sl: an expert whose rows do not follow the layer (a channel far below the layer's, pushed under
    its slot neighbors by sl) gets the difference s - sl as factors of its own, which the reducers undo per route."""
    pos = n2 > 0
    srt = torch.where(pos, n2, torch.full_like(n2, float("inf"))).sort(dim=1).values
    med2 = srt.gather(1, ((pos.sum(1) - 1).clamp(min=0) // 2)[:, None])[:, 0]  # the median row that is not zero
    s0 = _cs_pass(n2, med2, torch.zeros(n2.shape, dtype=torch.int32, device=n2.device))
    sl = s0.amax(dim=0).clamp(max=CS_SMAX)
    s = _cs_pass(n2, med2, sl[None].expand(n2.shape).contiguous()).clamp(max=CS_SMAX)
    return s, sl


def cs_scales(cfg, s2):
    """The E8M0 scales of W2 as the kernel reads them (e8m0_shuffle of [E H, I / 32]: 256 B per (32 rows, 8 scale
    blocks)) -> a view [E, H / 32, SCK2, 4, 16, 2, 2] = (expert, row // 32, block // 8, block % 4, row % 16,
    block // 4 % 2, row // 16 % 2)."""
    return s2.reshape(-1)[: cfg.E * cfg.s2_bytes].view(cfg.E, cfg.H // 32, cfg.SCK2, 4, 16, 2, 2)


def cs_norms(cfg, w2, s2):
    """Packed MXFP4 down projection (the op's w2, s2) -> (squared norm of every row [E, H], float64; the smallest
    E8M0 byte in 1 .. 254 of every row [E, H], 255 where it has none).  A weight is c / 2 x 2^(byte - 127) with c in
    (0, 1, 2, 3, 4, 6, 8, 12): a scale block's 32 squares sum to an integer times 4^(byte - 128), so the float64 sum is
    exact while the scale bytes of a row lie within 20 of each other.  Bytes 0 and 255 (the kernel's scale is then
    0 or infinite) count as zero rows here and are never folded."""
    E, H, I = cfg.E, cfg.H, cfg.I  # noqa: E741
    mag = torch.tensor([0, 1, 2, 3, 4, 6, 8, 12] * 2, dtype=torch.int32, device=w2.device) ** 2
    lut = (mag[:, None] + mag[None, :]).reshape(256)  # a byte holds two codes
    codes = w2.reshape(-1).view(E, H // 16, I // 64, 2, 16, 16)  # shuffle_weight: (row // 16, K // 64, K // 32 % 2, row % 16, 16 B = 32 codes)
    e8 = cs_scales(cfg, s2).permute(0, 1, 6, 4, 2, 5, 3).reshape(E, H, cfg.SCK2 * 8)[:, :, : I // 32].to(torch.int32)
    ok = (e8 > 0) & (e8 < 255)
    n2 = torch.empty((E, H), dtype=torch.float64, device=w2.device)
    for e in range(E):
        ss = lut[codes[e].long()].sum(-1).permute(0, 3, 1, 2).reshape(H, I // 32)  # 4 x the squares of a scale block, in units of 4^(byte - 127)
        n2[e] = torch.where(ok[e], torch.ldexp(ss.double(), 2 * (e8[e] - 128)), torch.zeros((), dtype=torch.float64, device=w2.device)).sum(-1)
    return n2, torch.where(ok, e8, torch.full_like(e8, 255)).amin(dim=2)


def cs_tables(cfg, w2, s2):
    """ZMoeConfig.slab_cs: the op's packed W2 -> (s [E, H], sl [H] int32: cs_exponents of its row norms, s cut where a
    folded byte would go below CS_FLOOR; buf uint8, cfg.cs_bytes: the reducers' tables; fold uint8 or None).
      buf: CS_HDR bytes   dword 0: bit 1 if sl != 0 anywhere, bit 0 if s != sl in a row that is not zero (a row without
                          energy makes partials of 0 whatever its factor: it never asks for the per-route copy.  An
                          all-zero expert with scale bytes below CS_FLOOR has its exponents cut to 0 and would
                          otherwise put all E experts on that copy)
           4 H bytes      the layer's factors, fp32 [H / 8 slots][8] = 2^sl in the slot's order
           4 E H bytes    the experts' own factors, fp32 [E][H / 8][8] = 2^(s - sl)
      fold: None when every exponent is 0 (the kernel then reads the caller's scales); else E x s2_bytes of E8M0 scales
           in the kernel's layout with s[e, c] subtracted from every byte in 1 .. 254 of row (e, c): the kernel of a
           slab_cs build reads them in place of s2 (an MXFP4 scale block is 32 weights of ONE row: the sweeps then make
           2^-s x the partial, exactly, with plain q15's instructions).
    cfg.slab_cs = 2 / 3 (measurements): bit 1 / bits 1 and 0 of the header are set and the fold is a copy, whatever the
    exponents are.  Nothing of the caller's tensors is written."""
    n2, low = cs_norms(cfg, w2, s2)
    s, sl = cs_exponents(n2)
    s = torch.minimum(s, (low - CS_FLOOR).clamp(0, CS_SMAX).to(torch.int32))
    force = int(cfg.slab_cs)
    d = s - sl[None]
    buf = torch.zeros(cfg.cs_bytes, dtype=torch.uint8, device=s2.device)
    buf[:4].view(torch.int32)[0] = (2 if force >= 2 or bool((sl != 0).any()) else 0) | (1 if force >= 3 or bool(((d != 0) & (n2 > 0)).any()) else 0)
    two = lambda x: torch.ldexp(torch.ones(x.shape, dtype=torch.float32, device=s2.device), x)  # noqa: E731
    buf[CS_HDR : CS_HDR + 4 * cfg.H].view(torch.float32)[:] = two(cs_slots(sl[None])).reshape(-1)
    buf[CS_HDR + 4 * cfg.H :].view(torch.float32)[:] = two(cs_slots(d)).reshape(-1)
    fold = None
    if force >= 2 or bool((s != 0).any()):
        old = cs_scales(cfg, s2).to(torch.int16)
        sub = s.view(cfg.E, cfg.H // 32, 2, 16).permute(0, 1, 3, 2)[:, :, None, None, :, None, :].to(torch.int16)  # (expert, row // 32, -, -, row % 16, -, row // 16 % 2)
        new = torch.where((old > 0) & (old < 255), old - sub, old)
        assert int(new.min()) >= 0 and int(new.max()) <= 255
        fold = new.to(torch.uint8).reshape(-1).contiguous()
    return s, sl, buf, fold


def compile_only(cfg: ZMoeConfig, compute=True, p1kt=False, p1skew=()):
    """Compile the kernels of a build without running them (ISA dumps: FLYDSL_DUMP_IR=1 FLYDSL_DUMP_DIR=...): the compute
    kernel (compute=False: not), the plan tail and, with cfg.plan_one, the one-launch plan kernel (p1kt: its debug build)."""
    s = torch.cuda.current_stream()
    if compute:
        compile_zmoe(cfg)._compile_only(*([0] * 15), 1, 1, 1, 0, 0, 0, 0, 0, 1, 1, s)
    if cfg.bal_on:
        compile_plan_tail(cfg)._compile_only(*([0] * 6), 1, 0, 1, 0, 0, 1, 1, s)
    elif cfg.LOCK:  # the lock sorter and the plan tail: one launcher
        compile_plan_tail(cfg)._compile_only(*([0] * 7), 1, 16, 1, 1, 0, 1, 1, 0, 0, 0, 0, *((0, 0, 0, 0) if cfg.DUP else ()), 1, s)
    elif cfg.DUP:
        compile_plan_tail(cfg)._compile_only(*([0] * 6), 1, 0, 1, 0, 0, 0, 0, 1, s)
    else:
        compile_plan_tail(cfg)._compile_only(*([0] * 6), 1, 0, 1, 1, s)
    if cfg.P1:
        compile_plan_tail(cfg, one=True, p1kt=p1kt, p1skew=p1skew)._compile_only(*([0] * 11), 1, 1, 0, 1, 0, 1, s)


def grid_slices(n_tiles, U, g, cus=256, seam=24):
    """Host mirror of the kernel's grid rule (auto): the equal slices every tile is cut into (each a workgroup), or
    0: the equal-unit cut of the whole grid (direct plan) / the plan's cut by work (sorter plan).  With the sorter
    plan the rule also needs tiles of near-equal cost (kernel/cut.py: near_equal)."""
    kf = g // max(n_tiles, 1)
    kq = 1
    for j in range(1, U.bit_length()):
        if kf >= 1 << j:
            kq = 1 << j
    if U >= 3 and kf == 3:
        kq = 3
    ge_a = n_tiles * kq
    pays = n_tiles * (cus - ge_a) * 338 < seam * (662 * cus + 338 * ge_a)
    return kq if 0 < n_tiles <= g and pays else 0


def pass_cut_share(n_tiles, U, g, pcut, cus=256, seam=24):
    """Host mirror of the pass-aligned cut (ZMoeConfig.pass_cut, direct plan, g = None): units per share, or 0 when
    the call does not take it (aligned by the grid rule, more tiles than workgroups, or switched off: pcut = 0).
    Rank w then owns the units [w s, (w + 1) s) of T = n_tiles U, on ceil(T / s) workgroups."""
    if not pcut or not 0 < n_tiles <= g or grid_slices(n_tiles, U, g, cus, seam):
        return 0
    return max(pcut * -(-n_tiles * U // (pcut * g)), pcut)


def grid_rule(n_tiles, U, g, cus=256, seam=24):
    """The workgroups that work under the grid rule, of a grid of g, when the units are cut equally (the direct
    plan; with the sorter plan the cut table decides when the rule does not align)."""
    kq = grid_slices(n_tiles, U, g, cus, seam)
    return n_tiles * kq if kq else max(1, min(g, n_tiles * U))


def schedule_cut(nme, U, g, model, xcds=8):
    """Host view of the schedule with the plan's work-based cut (kernel/cut.py): per launch id -> (rank, [(tile, a, b)])."""
    ge, cut, _ = ZC.cut_table(list(nme), U, g, model)
    out = []
    for bid in range(g):
        if bid >= ge:
            out.append((bid, []))
            continue
        w = xcd_rank(bid, ge, xcds)
        u, u1, pieces = cut[w], cut[w + 1], []
        while u < u1:
            st = u // U
            b = min(u1, (st + 1) * U) - st * U
            pieces.append((st, u - st * U, b))
            u = st * U + b
        out.append((w, pieces))
    return out


def schedule(n_tiles, U, g, xcds=8, auto=False, cus=256, seam=24):
    """Host view of the in-kernel schedule (same closed-form functions): per launch id -> (rank, [(tile, a, b)])."""
    T_ = n_tiles * U
    kq = grid_slices(n_tiles, U, g, cus, seam) if auto else 0
    ge = n_tiles * kq if kq else max(1, min(g, T_))
    out = []
    for bid in range(g):
        if bid >= ge:
            out.append((bid, []))
            continue
        w = xcd_rank(bid, ge, xcds)
        (u, u1), pieces = unit_range(w, T_, ge), []
        if kq:
            u, u1 = (w // kq) * U + (w % kq) * U // kq, (w // kq) * U + (w % kq + 1) * U // kq
        while u < u1:
            st = u // U
            b = min(u1, (st + 1) * U) - st * U
            pieces.append((st, u - st * U, b))
            u = st * U + b
        out.append((w, pieces))
    return out


# --------------------------------------------------------------------------------------------- host op
def _run(exe, *args):
    cf = getattr(exe, "_cf", None)
    if cf is not None:
        cf(*args)
    else:
        exe._cf = flyc.compile(exe, *args)  # compiles and runs


_STREAMS = {}


def _current_stream(index):
    """torch.cuda.current_stream() without a new Stream per call (2.1 of 80 microseconds at M = 1, first system)."""
    sd = torch._C._cuda_getCurrentStream(index)
    st = _STREAMS.get(sd)
    if st is None:
        st = _STREAMS[sd] = torch.cuda.Stream(stream_id=sd[0], device_index=sd[1], device_type=sd[2])
    return st


ARENA_ALIGN = 2 << 20  # every work buffer of an op with its own allocator starts on a multiple of this in the arena


LOCK_PLACE = 1 << 30  # bytes: cfg.lock_on, one arena: the buffers behind the slab plane keep their place modulo this (ZMoe._buffers)


def arena_layout(nbytes):
    """Byte offsets of buffers of nbytes[i] bytes laid one after the other on ARENA_ALIGN multiples -> (offsets, total)."""
    offs, off = [], 0
    for n in nbytes:
        offs.append(off)
        off += (n + ARENA_ALIGN - 1) // ARENA_ALIGN * ARENA_ALIGN
    return offs, off


STAMP_MAX = 0x7FFFFFF0  # the plan stamp of the duplicate check starts again here (it is an int32 kernel argument)


def _route_tensors(topk_ids, topk_w):
    """The routing as the kernels read it: contiguous int32 ids and float32 weights.  Anything else (int64 ids from
    torch.topk, a strided view) is converted here; passed on as it is, it would be read as int32 words: a wrong y
    with status 0 (measured before this conversion existed).  Nothing is done for tensors that are already right."""
    if topk_ids.dtype != torch.int32 or not topk_ids.is_contiguous():
        topk_ids = topk_ids.to(torch.int32).contiguous()
    if topk_w.dtype != torch.float32 or not topk_w.is_contiguous():
        topk_w = topk_w.to(torch.float32).contiguous()
    return topk_ids, topk_w


_BACKOFF_RNG = random.SystemRandom()  # the system's entropy at every draw: no state, so nothing is shared with the global
# `random` (callers seed that alike), with another process or with a forked child (and this module reads nothing of `os`)


def _backoff_draw(bound_s):
    """cfg.backoff: a time in [0, bound_s), so that two processes that reached this line at the same instant draw
    different waits."""
    return _BACKOFF_RNG.random() * bound_s


class ZMoe:
    """Owns the preshuffled weights, the plan buffers, the slab plane and the flags of one op instance.

    Wg, Wu [E, I, H] and W2 [E, H, I] are indexed by GLOBAL expert id, also when an expert_mask is used.

    y = op(x, topk_ids, topk_w, g=256)  plans, launches, synchronizes and checks (finish()).
    Unchecked use: op(..., check=False) any number of times, then op.finish(); a deadline can then only be
    repaired for the last launch, for earlier ones finish() raises.
    Deferred check: op(..., check="next") returns right after the launch (no synchronization, no read-back); the
    status word of that launch is read at the start of the next call on this op (or by finish()): a failure of the
    earlier launch is repaired there if it was the only unchecked one (same rules as finish()), else raised.
    """

    check = True  # __call__ ends with finish()
    direct = True  # __call__ plans in the compute kernel when cfg.direct_ok(M) (with or without an expert mask)
    serialize = True  # see _serialise; the tests switch it off to exercise the raw kernel
    lock_rule = True  # cfg.lock_on: False = the lock sorter with its rule switched off (tests, timing of the plan path: the default plan)
    sorter_fix = True  # plan with the copy of FlyDSL's sorter that has the P23 race removed (kernel/sorter.py);
    #                    False: FlyDSL's sorter as it is at the pinned commit (measured: wrong rows next to a second process)
    _inflight = {}  # device -> stream of the last Z-MoE launch of this process

    def __init__(self, cfg: ZMoeConfig, Wg=None, Wu=None, W2=None, share=None, packed=None, alloc=None):
        """alloc (default None: every work buffer is its own torch allocation): a callable nbytes -> contiguous uint8
        tensor on the weights' device.  Then ALL work buffers of this op (slab plane, h scratch, plan tables, flags,
        sorter output) are views of ONE such arena at fixed offsets (every buffer starts on a 2 MiB multiple), so
        the caller decides where they live.  Results do not depend on it.
        share: another ZMoe of the same shape whose preshuffled weights are reused (e.g. a ktime build).
        packed (w_dtype "fp4", instead of Wg / Wu / W2): (w1, s1, w2, s2) uint8, the tensors moe_2stage_a16wmix
        takes: w1 = shuffle_weight(codes [E*2I, H/2]) (rows of an expert: I gate, then I up), w2 =
        shuffle_weight(codes [E*H, I/2]), s1 / s2 = e8m0_shuffle of the E8M0 scales [E*2I, H/32] / [E*H, I/32]."""
        self.cfg = cfg
        self.alloc = alloc
        if share is not None:
            self.w1, self.s1, self.w2, self.s2 = share.w1, share.s1, share.w2, share.s2
        elif cfg.fp4:
            self.w1, self.s1, self.w2, self.s2 = packed
            assert self.w1.numel() == cfg.E * cfg.w1_bytes and self.w2.numel() == cfg.E * cfg.w2_bytes
            assert self.s1.numel() >= cfg.E * cfg.s1_bytes and self.s2.numel() >= cfg.E * cfg.s2_bytes
            assert all(t.dtype == torch.uint8 and t.is_contiguous() for t in packed)
        else:
            assert Wg.shape == (cfg.E, cfg.I, cfg.H) and Wu.shape == Wg.shape and W2.shape == (cfg.E, cfg.H, cfg.I)
            self.w1, self.w2 = preshuffle_weights(Wg, Wu, W2)
            self.s1 = self.s2 = None
        self.dev = self.w1.device
        self._didx = self.dev.index if self.dev.index is not None else torch.cuda.current_device()
        self._wptr = (self.w1.data_ptr(), self.s1.data_ptr() if cfg.fp4 else 0, self.w2.data_ptr(), self.s2.data_ptr() if cfg.fp4 else 0)
        # cfg.slab_cs (a q15 build): the tables of channel factors and, where an exponent is not zero, the op's own copy of
        # the W2 scales with the exponents folded in (cs_tables), made once per VERSION of the packed W2 for all builds on
        # these weights (share; _cs_sync: made again when the caller changes w2 / s2 in place).
        # The tables' address rides in the kernel's debug-buffer argument (compute); self.s2 stays the caller's tensor:
        # the fp32 builds (the op's twin, the fallback of finish()) read it.
        self._csh = getattr(share, "_csh", None)  # (None: no share, or a share that is not a ZMoe: tests hand in a namespace of the weights)
        if self._csh is None:
            self._csh = {}
        self.cs_exp = self.cs_layer = self.cst = self.s2c = None
        self._csp = 0  # the tables' address (read per launch: no property of cfg on the host path)
        self._csv = None  # the versions of (w2, s2) this build's tables and pointers are of (compute); None: nothing to follow
        if cfg.CS:
            self._cs_sync()
        self.cost = self.cost_model()
        self._cmax = max(ZC.cost_blocks(n, cfg.U, m) for n in range(1, cfg.nm + 1) for m in (self.cost, self.cut_model(0)))
        self.kernel = compile_zmoe(cfg)
        self.plan_tail = compile_plan_tail(cfg, self.cost)
        self.plan1 = compile_plan_tail(cfg, self.cost, one=True) if cfg.P1 else None  # cfg.plan_one: sorter + plan tail as one kernel
        self._hotp = bool(cfg.HOT and ZC.hot_ok(cfg.nm, cfg.U, self.cost))  # cfg.hot_even: the one-launch plan of this build can lay hot experts evenly (compile_plan_tail: HOTP)
        self._plan_auto = None  # ... the last plan() was made for the rule's grid (g = None)
        self.plan_ones = 0  # plans made by it
        self.plan_fallbacks = 0  # ... that did not complete (flag wait deadline) and were made again by the sorter's kernels (finish)
        self._p1_skip = False  # the next plan: the sorter's kernels (finish, after such a plan)
        self._p1dbg = 0  # debug: address of the stamp buffer of a p1kt build of the one-launch plan
        self.flags = None
        # equal-time shares (cfg.bal_on): the 8 factors of the XCDs and the feedback state (kernel/cut.py
        # BAL_*): all factors 1.0, gain 1 / 4, no dead band.  The plan kernel reads them (bal_fb: and moves them).
        self.bal = None
        if cfg.bal_on:
            self.bal = torch.zeros(ZC.BAL_WORDS, dtype=torch.int32, device=self.w1.device)
            self.bal[:8] = ZC.BAL_SC
            self.bal[ZC.BAL_GAIN], self.bal[ZC.BAL_DEAD] = 64, 0  # measured: gain 1/4, no dead band
        self.kt = None
        self.epoch = 0  # launch counter of THIS flag buffer: only ever increases, so a stale flag never matches
        self.retries = 0  # relaunches after a flag-wait deadline (finish)
        self.backoffs, self.backoff_s = 0, 0.0  # cfg.backoff: waits before a deadline relaunch, and their sum in seconds (finish)
        self.fallbacks = 0  # relaunches through the sorter after a direct plan that did not apply (finish)
        self.wide_fallbacks = 0  # half-precision slab: calls recomputed with fp32 partials (a partial beyond the format's range)
        self.dedups = 0  # calls recomputed with the weights of duplicate expert ids of a token added up (cfg.dup_check, finish)
        self._stamp = 0  # plan counter: the value a plan stores into the dup word when a token names an enabled expert twice
        self._stamp_ok = 0  # every plan up to this stamp is checked (or had its duplicates merged)
        self._dup_ids = None  # the int32 ids the last plan's check reads (held: the launch is asynchronous)
        self._wide = None  # the fp32-slab build of this op (same weights), made at the first such call
        self._route = None  # (topk_ids, topk_w, expert_mask) of the last plan()
        self._route_dedup = False  # ... whose topk_w has the weights of duplicate expert ids added up
        self._tail_stamp = 0
        self._cap = None
        self._lock_count = {}  # cfg.lock_on: has_mask -> the count launchers of FlyDSL's sorter
        self._lock_fit = {}  # cfg.lock_on: (M, g) -> the rule's arithmetic holds for such a call (kernel/cut.py lock_fits)
        self._lock_p1 = {}  # cfg.lock_on, the one-launch plan: (M, g) -> True: that, and the lock line fits the present buffers (_lock_p1_ok)
        self._emap = (None, None, None)
        self._mkey = None  # the mask tensor whose bits the direct plans read (None: all experts)
        self._pending = 0  # launches since the last finish()
        self._defer = False  # a launch with check="next" is waiting for its status read
        self._last = None

    def cost_model(self):
        """The cost model of the plan's cut (kernel/cut.py).  A subclass may override it to try another cost model."""
        return ZC.model(self.cfg.H, self.cfg.bpe, self.cfg.nm)

    def cut_model(self, lv=None):
        """The cost model the plan tail cuts with.  cfg.fit: sub-tiles below the build's own height (level lv < LVT) are
        cut with the model of the build of their height (they are swept with its layout, ZMoeConfig.lay)."""
        c = self.cfg
        return self.cost if not c.fit or lv is None or lv == c.LVT else fit_low_model(c, self.cost)

    def _buffers(self, M, g):
        cfg = self.cfg
        if self._cap is None or self._cap[0] < M or self._cap[1] < g:
            if self._cap is not None:
                torch.cuda.synchronize()  # nothing may still be using the old buffers
                M, g = max(M, self._cap[0]), max(g, self._cap[1])
            r_max = M * cfg.K + cfg.E * cfg.BM
            n_tiles = M * cfg.K // cfg.BM + min(cfg.E, M * cfg.K)
            n_sort = n_tiles
            if cfg.LOCK:  # row pieces: every hot rank a tile of its own, fewer than g of them
                n_tiles += g
                r_max += g * cfg.BM
            if cfg.fit:  # shorter tiles than BM rows: the token plan's 16-row tiles (any number); the plan tail's sub-tiles (up to the grid)
                md = min(M, DMAX)
                n_tiles = max(n_tiles, g, md * cfg.K // 16 + min(cfg.E, md * cfg.K) if cfg.direct2 else 0)
            self._hcap = workers = min(g, n_tiles * cfg.U)  # ge <= min(g, T)
            n_slabs = n_tiles + workers - 1  # slab index = tile + rank
            d = self.dev
            if self.alloc is None:
                self.sorted_ids = torch.empty(r_max, dtype=torch.int32, device=d)
                self.sorted_w = torch.empty(r_max, dtype=torch.float32, device=d)
                # (plan_one: zeros, so that every entry is an expert id whatever a plan that did not complete left unwritten)
                self.sorted_e = (torch.zeros if cfg.P1 else torch.empty)(r_max // cfg.BM + 1, dtype=torch.int32, device=d)
                nvb = torch.zeros(CUT_OFF // 4 + cut_tw(g) + (g + n_sort * (2 * cfg.nm + 1) if cfg.fit else n_tiles) + 4, dtype=torch.int32, device=d)
                self.sorter_sink = torch.empty((1, 64), dtype=torch.bfloat16, device=d)  # the sorter API zero-fills a buffer
                self.rmeta = torch.randint(-(2**31), 2**31 - 1, (M * cfg.K,), dtype=torch.int32, device=d)  # dirty on purpose
                self.ws = torch.empty((n_slabs * cfg.slab_bytes + 63) // 64 * 16, dtype=torch.float32, device=d)
                # h scratch: slot (XCD, worker); chain seams: behind them a shared slot per tile (the h of a cut tile)
                self.hs = torch.empty((cfg.XCDS * workers + (n_tiles if cfg.chain_on else 0)) * cfg.h_bytes // 2, dtype=torch.bfloat16, device=d)
                self.flags = torch.zeros(((2 * g if cfg.bal_fb else g) + 1 + (n_slabs + 1 if cfg.frontier else 0)) * FLAG_STRIDE // 4, dtype=torch.int32, device=d)  # epoch continues: > 0 (bal_fb: + a busy word per launch id; frontier: + a progress line per slab)
                self.ps = torch.empty(cfg.XCDS * g * PLAN_SLOT // 4 + mask_words(cfg.E), dtype=torch.int32, device=d)  # direct plan tables: slot (XCD, launch id)
                self.pc = torch.zeros(cfg.E * P1_STRIDE // 4, dtype=torch.int32, device=d) if cfg.P1 else None  # plan_one: the experts' count lines
                if cfg.LOCK:  # the sorter's workspace (its count kernels fill it, the lock sorter reads it): a byte per (expert, token), the experts' row counts
                    self.lws = torch.empty(self._lws_words(M), dtype=torch.int32, device=d)
            else:  # the same buffers as views of one arena from the caller's allocator; same sizes, same initial values
                spec = (("ws", torch.float32, (n_slabs * cfg.slab_bytes + 63) // 64 * 16), ("hs", torch.bfloat16, (cfg.XCDS * workers + (n_tiles if cfg.chain_on else 0)) * cfg.h_bytes // 2),
                        ("ps", torch.int32, cfg.XCDS * g * PLAN_SLOT // 4 + mask_words(cfg.E)), ("flags", torch.int32, ((2 * g if cfg.bal_fb else g) + 1 + (n_slabs + 1 if cfg.frontier else 0)) * FLAG_STRIDE // 4),
                        ("nvb", torch.int32, CUT_OFF // 4 + cut_tw(g) + (g + n_sort * (2 * cfg.nm + 1) if cfg.fit else n_tiles) + 4), ("sorted_ids", torch.int32, r_max), ("sorted_w", torch.float32, r_max),
                        ("sorted_e", torch.int32, r_max // cfg.BM + 1), ("rmeta", torch.int32, M * cfg.K), ("sorter_sink", torch.bfloat16, 64))  # fmt: skip
                if cfg.P1:  # behind the others: their offsets are those of a build without it
                    spec += (("pc", torch.int32, cfg.E * P1_STRIDE // 4),)
                if cfg.LOCK:  # (behind the others: their offsets in the arena are those of the build without lock_on)
                    spec += (("lws", torch.int32, self._lws_words(M)),)
                nbs = [n * torch.empty(0, dtype=dt).element_size() for _, dt, n in spec]
                if cfg.LOCK:
                    # the slab plane of a lock_on build is g slabs longer, so every buffer behind it would lie that
                    # much higher than in the build without lock_on (224 MiB: 64-row tiles, q15 partials, g 256).
                    # The plane's place in the arena is padded until the buffers behind it sit a multiple of
                    # LOCK_PLACE above their place in that build (memory that is never touched).
                    al = lambda n: (n + ARENA_ALIGN - 1) // ARENA_ALIGN * ARENA_ALIGN  # noqa: E731
                    w0 = ((n_sort + min(g, n_sort * cfg.U) - 1) * cfg.slab_bytes + 63) // 64 * 64  # bytes of the plane without lock_on
                    nbs[0] += -(al(nbs[0]) - al(w0)) % LOCK_PLACE
                offs, end = arena_layout(nbs)
                arena = self.alloc(end)
                assert arena.dtype == torch.uint8 and arena.dim() == 1 and arena.is_contiguous() and arena.numel() >= end and arena.device == d
                assert arena.data_ptr() % 64 == 0, "the arena must start on a 64-byte line"
                self.arena = arena
                v = {nm: arena[o : o + n * torch.empty(0, dtype=dt).element_size()].view(dt) for (nm, dt, n), o in zip(spec, offs)}
                self.sorted_ids, self.sorted_w, self.sorted_e, self.ws, self.hs, self.ps = v["sorted_ids"], v["sorted_w"], v["sorted_e"], v["ws"], v["hs"], v["ps"]
                nvb, self.flags, self.rmeta, self.sorter_sink = v["nvb"].zero_(), v["flags"].zero_(), v["rmeta"].random_(-(2**31), 2**31 - 1), v["sorter_sink"].view(1, 64)
                self.pc = v["pc"].zero_() if cfg.P1 else None
                if cfg.P1:
                    self.sorted_e.zero_()
                if cfg.LOCK:
                    self.lws = v["lws"]
            self.num_valid = nvb[:2]  # the sorter's row count ...
            self.cuts = nvb[CUT_OFF // 4 :]  # ... and the plan's cut table behind it
            self._cut_g = None
            self.ps[cfg.XCDS * g * PLAN_SLOT // 4 :] = -1  # behind the plan tables: the expert mask bits (all ones: no mask)
            self._mkey = None
            self.kt = ktime.KTimeBuf(g + (2 * (n_slabs + 1) if cfg.kpass else 0), d) if cfg.ktime else None
            self._nslabs = n_slabs
            self._lock_p1 = {}  # (the limits of the lock line are those of these buffers)
            self.hd = torch.empty((r_max, cfg.I), dtype=torch.bfloat16, device=d) if cfg.dump_h else None
            self._cap = (M, g)
            # addresses of the op's own buffers, in the kernel's argument order (data_ptr() per call: 1 microsecond)
            self._bptr = (self.sorted_ids.data_ptr(), self.sorted_w.data_ptr(), self.sorted_e.data_ptr(), self.num_valid.data_ptr(),
                          self.rmeta.data_ptr(), self.ws.data_ptr(), self.hs.data_ptr(), self.flags.data_ptr())  # fmt: skip
            self._st0 = self.flags[:1]  # the status word
            self._st2 = self.flags[:2]  # ... and the dup word behind it (cfg.dup_check)
            self._mkptr = self.ps.data_ptr() + (self.ps.numel() - mask_words(cfg.E)) * 4  # the expert mask bits behind the plan slots

    def _lock_ok(self, M, g, n_tiles_ub):
        """cfg.lock_on: the rule is on for a call of M tokens on a grid of g (its arithmetic holds: kernel/cut.py
        lock_fits, remembered per (M, g); ZMoe.lock_rule)."""
        lock = self._lock_fit.get((M, g))
        if lock is None:
            lock = self._lock_fit[M, g] = 1 if ZC.lock_fits(M, g, ZC.lock_cb(self.cfg.U, self.cfg.nm, self.cost), self.cfg.nm, n_tiles_ub) else 0
        return bool(lock) and ZMoe.lock_rule

    def _lock_p1_ok(self, M, g, n_tiles_ub):
        """cfg.lock_on, the one-launch plan: the rule's arithmetic holds for a call of M tokens on a grid of g (_lock_ok
        without the host's switch) and the lock line of such a call fits the tables and the 32-bit cut arithmetic
        (asserted the first time); remembered per (M, g) until the buffers are made again (_buffers)."""
        lock = self._lock_fit.get((M, g))
        if lock is None:
            lock = self._lock_fit[M, g] = 1 if ZC.lock_fits(M, g, ZC.lock_cb(self.cfg.U, self.cfg.nm, self.cost), self.cfg.nm, n_tiles_ub) else 0
        if not lock:
            return False
        cfg = self.cfg
        assert ZC.fits32(n_tiles_ub, cfg.U, g, self._cmax) and self.cuts.numel() >= cut_tw(g) + n_tiles_ub and self.sorted_ids.numel() >= M * cfg.K + (cfg.E + g) * cfg.BM
        self._lock_p1[M, g] = True
        return True

    def _lws_words(self, M):
        """cfg.lock_on: dwords of the sorter's workspace for M tokens (the layout of FlyDSL's multiphase path)."""
        c = self.cfg
        return (c.E * (-(-M // c.BM) * c.BM) + 3) // 4 + c.E + 1

    def _lock_plan(self, topk_ids, topk_w, expert_mask, g):
        """cfg.lock_on: the plan with lock-step row pieces.  The count kernels of FlyDSL's sorter (its multiphase
        path: one kernel up to 2048 tokens, three above; kernel/sorter.py's copy) fill the workspace; then ONE host call
        launches the lock sorter (the rule and the scatter, compile_lock_sort) and the plan tail.  Same host calls and
        kernel launches as the plan without lock_on."""
        cfg, M, d = self.cfg, topk_ids.shape[0], self.dev
        E, K, BM = cfg.E, cfg.K, cfg.BM
        mod = ZS.module()
        has_mask = expert_mask is not None
        if has_mask:
            assert expert_mask.dtype == torch.int32 and expert_mask.numel() == E and expert_mask.is_contiguous()
            mask_t = expert_mask
        else:
            mask_t = mod._dummy_mask_cache.get(d)
            if mask_t is None:
                mask_t = mod._dummy_mask_cache[d] = torch.ones(1, dtype=torch.int32, device=d)
        ms = -(-M // BM) * BM  # mesh bytes per expert
        msz = (E * ms + 3) // 4
        assert msz + E + 1 <= self.lws.numel()
        ls = self._lock_count.get(has_mask)
        if ls is None:  # (the launchers and the device constants: once per op)
            ls = self._lock_count[has_mask] = (mod._compile_moe_sorting_multiphase(num_experts=E, topk=K, unit_size=BM, has_mask=has_mask)[4], _lock_count3(E, K, BM, has_mask),
                                               2 * torch.cuda.get_device_properties(d).multi_processor_count, (E, K, BM, has_mask, d.index, "zmoe-lock"))  # fmt: skip
        p0v2, c3, k2_grid, key = ls
        stream = _current_stream(self._didx)
        cache = mod._multiphase_cf_cache
        if M <= 2048:  # (the split of FlyDSL's sorter itself: one count kernel up to 2048 tokens, three above)
            mod._launch_cached(cache, key + ("p0v2",), p0v2, (topk_ids, self.lws, mask_t, M, ms, msz), stream)
        else:
            ws_total = msz + E + 1
            mod._launch_cached(cache, key + ("count3",), c3, (topk_ids, self.lws, mask_t, M, ms, msz, ws_total, (M * K + k2_grid * 256 - 1) // (k2_grid * 256),
                                                             (ws_total + 1023) // 1024, k2_grid), stream)  # fmt: skip
        emap, nmap = self._expert_map(expert_mask)
        self._plan_M = M
        n_tiles_ub = M * K // BM + min(E, M * K) + g
        assert ZC.fits32(n_tiles_ub, cfg.U, g, self._cmax), "cut table arithmetic is 32 bit"
        assert self.cuts.numel() >= cut_tw(g) + n_tiles_ub and g < 1 << TW_SH and cfg.U < 1 << (31 - TW_SH)
        assert self.sorted_ids.numel() >= M * K + (E + g) * BM
        self._cut_g = g
        # the rule's arithmetic holds for this call (a closed form of M and g; else the rule is off: the default plan)
        lock = self._lock_fit.get((M, g))
        if lock is None:  # (remembered per (M, g), as the op's other closed forms: the host arithmetic costs 5 - 10 microseconds)
            lock = self._lock_fit[M, g] = 1 if ZC.lock_fits(M, g, ZC.lock_cb(cfg.U, cfg.nm, self.cost), cfg.nm, n_tiles_ub) else 0
        lock = lock if ZMoe.lock_rule else 0
        args = (self.lws.data_ptr(), topk_w.data_ptr(), self.sorted_ids.data_ptr(), self.sorted_w.data_ptr(), self.sorted_e.data_ptr(), self.num_valid.data_ptr(),
                mask_t.data_ptr() if has_mask else 0, M, ms, msz, g, E if has_mask else 0, lock, self.sorted_ids.numel(),
                self.rmeta.data_ptr(), emap, self.cuts.data_ptr(), nmap)  # fmt: skip
        if cfg.DUP:
            args += (self._dup_ids.data_ptr(), self._mkptr, self._bptr[7], self._tail_stamp)
        # (the plan tail of a lock_on build has no per-row work: a lane per route for the duplicate check, else one workgroup)
        _run(self.plan_tail, *args, (M * K + 255) // 256 if cfg.DUP else 1, _current_stream(self._didx))

    def _cs_ver(self):
        """cfg.slab_cs: the version counters of the packed (w2, s2): torch counts every in-place operation on a tensor
        or on a view of it.  None: tensors made in inference mode have no counter (nothing can be followed)."""
        if self.w2.is_inference() or self.s2.is_inference():
            return None
        return (self.w2._version, self.s2._version)

    def _cs_sync(self, force=False):
        """cfg.slab_cs: this build's tables, folded scales and kernel arguments for the packed W2 AS IT IS NOW.
        The exponents are made from the caller's packed tensors and the fold is a copy of its scales.  A caller that
        writes other weights into the SAME tensors would get the output of exponents that no longer fit them (measured:
        512 of 512 elements of a column outside the tolerance, err / tol 7,482) where the default and plain q15 follow
        its tensors.  So compute() compares the tensors' version counters at every launch
        (two attribute reads) and comes here when one moved: the tables and the fold are made again (cs_tables) in
        front of that launch, the tables into the buffer they have; the builds that share them (`share`) see the
        counters at their own next launch and take the new pointers here.  force (ZMoeOp.cs_remake): made again
        whatever the counters say: for a write they do not count (see ZMoeOp)."""
        h = self._csh
        ver = self._cs_ver()
        if force or "buf" not in h or h["ver"] != ver:
            exp, layer, buf, fold = cs_tables(self.cfg, self.w2, self.s2)
            if "buf" in h:  # made again: no launch may be reading the old ones while they are rewritten
                torch.cuda.synchronize(self.dev)
                h["buf"].copy_(buf)  # (the tables keep their address)
                buf = h["buf"]
                if fold is not None and h["fold"] is not None:
                    h["fold"].copy_(fold)
                    fold = h["fold"]
                h["remade"] = h.get("remade", 0) + 1
            h["exp"], h["layer"], h["buf"], h["fold"], h["ver"] = exp, layer, buf, fold, ver
            h["word"] = int(buf[:4].view(torch.int32)[0])  # the header's word, on the host: ZMoeOp(fast=True) picks its line by it (kernel/op.py FAST_LINE_CS)
        self.cs_exp, self.cs_layer, self.cst, self.s2c = h["exp"], h["layer"], h["buf"], h["fold"]
        self._wptr = (*self._wptr[:3], (self.s2c if self.s2c is not None else self.s2).data_ptr())
        self._csp, self._csv = self.cst.data_ptr(), ver

    def _expert_map(self, mask):
        """Local (sorter) -> global expert id for an expert mask; cached per mask tensor version."""
        if mask is None:
            return 0, 0
        key = (mask.data_ptr(), mask._version)
        if self._emap[0] != key:
            assert mask.numel() == self.cfg.E, f"expert_mask has {mask.numel()} entries, E = {self.cfg.E}"
            emap = torch.nonzero(mask.flatten() != 0).flatten().to(torch.int32)
            self._emap = (key, emap, mask)  # holding the mask keeps the key unique
        return self._emap[1].data_ptr(), self._emap[1].numel()

    def _mask_bits(self, mask):
        """The expert mask of the direct plans: a bit per expert behind the plan slots; rewritten only when the mask
        tensor (or its version) changes."""
        key = None if mask is None else (mask.data_ptr(), mask._version)
        if key == self._mkey:
            return
        nw = mask_words(self.cfg.E)
        tail = self.ps[self.ps.numel() - nw :]
        if mask is None:
            tail.fill_(-1)
            self._mhold = None
        else:
            assert mask.numel() == self.cfg.E, f"expert_mask has {mask.numel()} entries, E = {self.cfg.E}"
            b = torch.zeros(nw * 32, dtype=torch.int64, device=self.dev)
            b[: self.cfg.E] = (mask.flatten() != 0).to(torch.int64)
            w = (b.view(nw, 32) << torch.arange(32, device=self.dev)).sum(1)
            tail.copy_(torch.where(w >= 2**31, w - 2**32, w).to(torch.int32))
            self._mhold = mask  # holding the mask keeps the key unique
        self._mkey = key

    def _serialise(self, launch):
        """No kernel of a Z-MoE call runs while the compute launch of another stream is in flight: two compute
        launches can starve each other (module docstring), and a plan whose two kernels ran next to a compute
        launch was wrong in 8 of 300 calls (measured, first system; 0 of 600 when serialized)."""
        stream = _current_stream(self._didx)
        if ZMoe.serialize:
            last = ZMoe._inflight.get(self.dev)
            if last is not None and last is not stream:
                last.synchronize()
            if launch:
                ZMoe._inflight[self.dev] = stream
        return stream

    def plan(self, topk_ids, topk_w, expert_mask=None, g=None, dedup=False):
        """Sorter launch + plan tail.  topk_ids i32 [M, K], topk_w f32 [M, K]; expert_mask i32 [E] (0 = routes
        to that expert are dropped).  g: the grid the cut table is made for (None: one workgroup per CU); compute()
        at another grid remakes the table (one more tiny launch).
        dedup (finish() only): topk_w already carries, in every slot, the sum over the slots of its token that name
        the same expert; the plan's duplicate check is off for this plan."""
        cfg, M = self.cfg, topk_ids.shape[0]
        topk_ids, topk_w = _route_tensors(topk_ids, topk_w)
        self._route = (topk_ids, topk_w, expert_mask)
        self._route_dedup = dedup
        if cfg.DUP:
            self._mask_bits(expert_mask)  # (rewritten only when the mask tensor changes)
            self._dup_ids = topk_ids
            if self._stamp >= STAMP_MAX:  # the stamp is an int32 kernel argument: start again at 1.  A duplicate
                torch.cuda.synchronize()  # that an unchecked launch found and nobody has read yet stays visible as stamp 1.
                d = self._st2.tolist()[1]
                self.flags[1] = d if d < 0 else 1 if d > self._stamp_ok else 0  # (negative: a one-launch plan that did not complete)
                self._stamp, self._stamp_ok = 1, 0
                if self.pc is not None:
                    self.pc.zero_()  # the count lines of the one-launch plan carry the stamp as their epoch
            self._stamp += 1
            self._tail_stamp = 0 if dedup else self._stamp
            if dedup:
                self._stamp_ok = self._stamp
        self._serialise(False)
        gg = cfg.CUS if g is None else g
        self._plan_auto = g is None
        ntu = M * cfg.K // cfg.BM + min(cfg.E, M * cfg.K) + (gg if cfg.LOCK else 0)  # (lock_on: every hot rank a tile of its own)
        if self.plan1 is not None and not self._p1_skip and M <= P1_MMAX and ntu <= P1_TMAX and (not cfg.LOCK or ((self._lock_p1.get((M, gg)) or self._lock_p1_ok(M, gg, ntu)) and ZMoe.lock_rule)):
            # cfg.plan_one: the sorter and the plan tail as ONE launch, a workgroup per expert and one for the cut table
            # (a lock_on build: with the lock rule inside; a call whose rule is off on the host goes to the lock path below.
            #  The rule's arithmetic and the limits of the lock line are ONE lookup per call, _lock_p1: evaluated every
            #  time, they were 0.7 microseconds of host time in every call of such a build)
            self._plan_M = M
            self._tail_ok(gg)
            self._cut_g = gg
            self.plan_ones += 1
            # (cfg.hot_even: the kernel is told whether the compute launch behind this plan runs the rule's grid: kernel/cut.py HOT_AUTO)
            _run(self.plan1, topk_ids.data_ptr(), topk_w.data_ptr(), *self._bptr[:5], self.cuts.data_ptr(), self._mkptr, self._bptr[7], self.pc.data_ptr(),
                 M, gg | ZC.HOT_AUTO if self._hotp and g is None else gg, self._tail_stamp, self._stamp, self._p1dbg, cfg.E + 1, _current_stream(self._didx))  # fmt: skip
            return
        self._p1_skip = False
        if cfg.LOCK:  # lock-step row pieces: the sorter's count kernels, then the lock sorter + plan tail
            self._lock_plan(topk_ids, topk_w, expert_mask, cfg.CUS if g is None else g)
            return
        ZS.sort(
            topk_ids, topk_w, self.sorted_ids, self.sorted_w, self.sorted_e, self.num_valid, self.sorter_sink,
            cfg.E, cfg.BM, expert_mask, in_tree=not ZMoe.sorter_fix,
        )  # fmt: skip
        emap, nmap = self._expert_map(expert_mask)
        self._plan_M = M
        self._tail(emap, nmap, cfg.CUS if g is None else g, (self.sorted_ids.numel() + 255) // 256)

    def _tail_ok(self, g):
        """The limits of the cut table for the last plan's token count and a grid of g."""
        cfg = self.cfg
        n_tiles_ub = self._plan_M * cfg.K // cfg.BM + min(cfg.E, self._plan_M * cfg.K)
        if cfg.fit:  # the tables of the sub-tiles; a tile entry is (first 16-row block, 24 bits | real blocks)
            assert self.cuts.numel() >= cut_tw(g) + g + n_tiles_ub * (2 * cfg.nm + 1) and n_tiles_ub * cfg.nm < 1 << 24
            n_tiles_ub = max(n_tiles_ub, g)
        assert ZC.fits32(n_tiles_ub, cfg.U, g, self._cmax), "cut table arithmetic is 32 bit"
        assert self.cuts.numel() >= cut_tw(g) + n_tiles_ub and g < 1 << TW_SH and cfg.U < 1 << (31 - TW_SH)
        assert not cfg.chain_on or (n_tiles_ub * cfg.U < 1 << ZC.CM_SH and self._cmax * g * 2048 < 2**31 and self.cost.chain_k <= 2048)

    def _tail(self, emap, nmap, g, grid):
        cfg = self.cfg
        self._tail_ok(g)
        self._cut_g = g
        if cfg.bal_on:
            _run(self.plan_tail, self.sorted_ids.data_ptr(), self.sorted_e.data_ptr(), self.num_valid.data_ptr(), self.rmeta.data_ptr(), emap,
                 self.cuts.data_ptr(), self._plan_M, nmap, g, self.bal.data_ptr(), self.flags.data_ptr(), self._cap[1], grid, _current_stream(self._didx))  # fmt: skip
            return
        if cfg.DUP:
            _run(self.plan_tail, self.sorted_ids.data_ptr(), self.sorted_e.data_ptr(), self.num_valid.data_ptr(),
                 self.rmeta.data_ptr(), emap, self.cuts.data_ptr(), self._plan_M, nmap, g,
                 self._dup_ids.data_ptr(), self._mkptr, self._bptr[7], self._tail_stamp, grid, _current_stream(self._didx))  # fmt: skip
            return
        _run(self.plan_tail, self.sorted_ids.data_ptr(), self.sorted_e.data_ptr(), self.num_valid.data_ptr(),
             self.rmeta.data_ptr(), emap, self.cuts.data_ptr(), self._plan_M, nmap, g, grid, _current_stream(self._didx))  # fmt: skip

    def set_factors(self, f):
        """bal_on: the factors of the 8 XCDs (launch id % 8), any positive scale; kept inside [0.8125, 1.1875] of
        their mean by the plan kernel.  Reads nothing; the next plan() uses them."""
        f = [float(v) for v in f]
        m = sum(f) / 8
        self.bal[:8] = torch.tensor([round(ZC.BAL_SC * v / m) for v in f], dtype=torch.int32, device=self.dev)

    def factors(self):
        """bal_on: the 8 factors as the plan kernel last left them (synchronizes), 1.0 = BAL_SC."""
        return self.bal[:8].tolist()

    def busy_words(self, g=None):
        """bal_fb: the busy time of every launch id of the last compute launch, in 10 ns ticks (0: did not work); synchronizes."""
        cap = self._cap[1]
        return self.flags.view(-1, FLAG_STRIDE // 4)[cap + 1 : cap + 1 + (cap if g is None else g), 0].tolist()

    def bal_schedule(self):
        """bal_on: host view of the last plan's table, read from the device (synchronizes) -> (ge, cut, kinds, r0)."""
        c = self.cuts.cpu().tolist()
        ge = c[0]
        w = c[CUT_HDR : CUT_HDR + ge + 1]
        return ge, [x & ((1 << ZC.CM_SH) - 1) for x in w], [(x >> ZC.CM_SH) & 15 for x in w], (c[2] >> 5) & 7 if c[2] & 16 else None

    def sorter_blocks(self):
        """Real 16-row blocks of every BM-row tile of the last sorter run (reads the sorter's output: synchronizes)."""
        c = self.cfg
        nt = int(self.num_valid[0].item()) // c.BM
        sid = (self.sorted_ids[: nt * c.BM].view(nt, c.nm, 16)[:, :, 0] & 0xFFFFFF) < self._plan_M
        return sid.sum(1).tolist()

    def tile_blocks(self):
        """Real 16-row blocks of every tile of the last plan (cfg.fit: of the plan tail's sub-tiles for its grid)."""
        n16 = self.sorter_blocks()
        return fit_split(n16, self.cfg.nm, self._cut_g)[1] if self.cfg.fit else n16

    def schedule(self, g=None):
        """Host view of the schedule of the last sorter plan at grid size g (reads the plan: synchronizes)."""
        c = self.cfg
        nme = self.tile_blocks()
        gg = c.CUS if g is None else g
        cost = self.cut_model(fit_split(self.sorter_blocks(), c.nm, gg)[0]) if c.fit else self.cost
        if g is None and grid_slices(len(nme), c.U, gg, c.CUS, c.SEAM) and ZC.tiles_near_equal(nme, c.U, cost):
            return schedule(len(nme), c.U, gg, c.XCDS, True, c.CUS, c.SEAM)
        return schedule_cut(nme, c.U, gg, cost, c.XCDS)

    def compute(self, x, y, g=None, direct=None, expert_mask=None):
        """The one compute launch (asynchronous).  Call finish() before using y.
        g: the grid; None: one workgroup per CU, the kernel picks how many of them work (the grid rule: grid_slices).
        direct = (topk_ids, topk_w): the kernel plans by itself (cfg.direct_ok(M)), dropping the routes to experts
        that expert_mask disables; else the last plan() is used (its mask was given to plan())."""
        cfg, M = self.cfg, x.shape[0]
        if self._csv is not None and (self.w2._version != self._csv[0] or self.s2._version != self._csv[1]):
            self._cs_sync()  # slab_cs: the caller changed the packed W2 in place: its tables and the fold again, then this launch
        auto = g is None
        g = cfg.CUS if auto else g
        assert 1 <= g and self._cap[0] >= M and self._cap[1] >= g and x.dtype == torch.bfloat16 and y.dtype == torch.bfloat16
        assert x.is_contiguous() and y.is_contiguous() and y.shape == (M, cfg.H)
        assert M * cfg.H * 2 < 2**31 and M < 2**24
        n_tiles_ub = M * cfg.K // cfg.BM + min(cfg.E, M * cfg.K) + (g if cfg.LOCK else 0)
        assert n_tiles_ub * cfg.U * g < 2**31
        if direct is None and self._cut_g != g and cfg.LOCK:  # lock_on: the row pieces depend on the grid: the whole plan again
            ids_, tw_, mask_ = self._route
            self.plan(ids_, tw_, mask_, None if self._hotp and auto else g, dedup=self._route_dedup)
        if direct is None and self._hotp and (self._cut_g != g or self._plan_auto != auto):
            # hot_even: the rows of a hot expert are laid for the grid the plan was told (evenly only where this launch
            # takes the aligned grid): a launch at another grid, or at the rule's grid behind a plan for a given one, plans again
            ids_, tw_, mask_ = self._route
            self.plan(ids_, tw_, mask_, None if auto else g, dedup=self._route_dedup)
        if direct is None and self._cut_g != g:  # the plan's cut table was made for another grid: remake it (workgroup 0 of the tail)
            self._serialise(False)
            self._tail(0, 0, g, 1)
        stream = self._serialise(True)
        if self.epoch >= cfg.EMAX:  # wrap: start over on cleared flags (frontier: and progress words, whose count shares the dword)
            torch.cuda.synchronize()
            self.flags[FLAG_STRIDE // 4 : (self._cap[1] + 1) * FLAG_STRIDE // 4] = 0
            if cfg.frontier:
                self.flags[FLAG_STRIDE // 4 :] = 0
            self.epoch = 0
        self.epoch += 1
        self._pending += 1
        self._last = (x, y, None if auto else g, direct, expert_mask)
        mode = 0
        if direct is not None:
            self._mask_bits(expert_mask)
            ids, tw = direct
            mode = cfg.direct_ok(M)
            assert mode and ids.dtype == torch.int32 and tw.dtype == torch.float32
            assert ids.is_contiguous() and tw.is_contiguous() and ids.shape == (M, cfg.K) and tw.shape == (M, cfg.K)
        if self.kt:
            self.kt.clear()
        dbg = self.kt.addr if self.kt else self.hd.data_ptr() if cfg.dump_h else self._csp  # (slab_cs: no debug build, the argument carries the tables; else 0)
        _run(
            self.kernel, x.data_ptr(), *self._wptr, *self._bptr, y.data_ptr(), dbg, M, self.epoch,
            self._hcap, ids.data_ptr() if direct else 0, tw.data_ptr() if direct else 0, mode, 1 if auto else 0, self.ps.data_ptr(), self._cap[1], g, stream,
        )  # fmt: skip

    def status(self):
        """Sticky status word: 1 = a reducer gave up waiting for worker flags (y is incomplete); 2 = the direct plan does
        not apply; 4 = no cut table for this grid; 8 = half-precision slab: a sum was not finite (see finish());
        32 (cfg.plan_one; kept in the dup word as the negative epoch of the plan) = the one-launch plan did not complete;
        16 (cfg.DUP; kept in the dword behind the status word, as the stamp of the plan that found it) = a token
        names an enabled expert twice in a sorter-plan launch that finish() has not repaired: y of that launch is wrong."""
        last = ZMoe._inflight.get(self.dev)  # the read-back waits for its own stream; anything else: synchronize
        if last is None or not ZMoe.serialize or last is not _current_stream(self._didx):
            torch.cuda.synchronize()
        if self.cfg.DUP:
            v = self._st2.view(torch.int64).item()  # both dwords at once (.tolist(): about 11 microseconds more per checked call, first system)
            st, dup = v & 0xFFFFFFFF, v >> 32
            return st | (16 if dup > self._stamp_ok else 0) | (P1_FAIL if dup < 0 else 0)  # (negative: the epoch of a one-launch plan that did not complete)
        return self._st0.item()

    def _backoff(self, attempt):
        """cfg.backoff, only on the way to a relaunch after a flag-wait deadline (status 1, or the one-launch plan's
        P1_FAIL): sleep a random time below backoff_ms (first relaunch of the call) or twice that (second)."""
        if not self.cfg.backoff:
            return
        t = _backoff_draw(1e-3 * self.cfg.backoff_ms * (1 << attempt))
        self.backoffs += 1
        self.backoff_s += t
        time.sleep(t)

    def finish(self):
        """Synchronize and check.  If a flag wait hit the deadline (another waiting kernel was co-resident),
        relaunch on the now idle device; raise if that is impossible or does not help."""
        self._defer = False
        if self._cap is None:  # nothing was ever launched
            return
        attempt = 0
        while attempt < 3:
            st = self.status()
            if st == 0:
                self._pending = 0
                self._stamp_ok = self._stamp  # every plan so far is checked
                return
            if st & P1_FAIL:  # cfg.plan_one: a workgroup of the one-launch plan gave up waiting for the experts' counts (another
                # waiting launch held CUs): the plan is incomplete and y with it.  This call again, planned by the sorter's
                # kernels (they wait for nothing); after three such plans the op stops using the one-launch plan.
                n, self._pending = self._pending, 0
                self.flags[0] = 0
                self.flags[1] = 0
                if n != 1 or attempt == 2:
                    raise RuntimeError(f"Z-MoE: the one-launch plan of one of {n} unchecked launches did not complete; y of that launch is wrong (status cleared)")
                self.plan_fallbacks += 1
                if self.plan_fallbacks >= 3:
                    self.plan1 = None
                self._backoff(attempt)
                x, y, g, _, mask = self._last
                ids, tw, _ = self._route
                self._p1_skip = True
                self.plan(ids, tw, mask, g, dedup=self._route_dedup)
                self.compute(x, y, g, None, mask)
                attempt += 1
                continue
            if st & 16:  # a token names an enabled expert twice (sorter plan): the sorter gave one row to the last of the
                # slots and the weights of the others were lost.  The routes of a token to one expert differ only in
                # their weight: this call again with the sum in every one of those slots (whichever the sorter keeps).
                if self._pending != 1 or self._route_dedup:
                    n, self._pending = self._pending, 0
                    self._stamp_ok = self._stamp
                    raise RuntimeError(f"Z-MoE: a token names an expert twice in one of {n} unchecked launches; y of that launch is wrong (check every call, or give distinct expert ids)")
                self.flags[0] = 0
                self._pending = 0
                self.dedups += 1
                x, y, g, _, mask = self._last
                ids, tw, _ = self._route
                tw = ((ids.unsqueeze(2) == ids.unsqueeze(1)).to(tw.dtype) * tw.unsqueeze(1)).sum(2)
                self.plan(ids, tw, mask, g, dedup=True)
                self.compute(x, y, g, None, mask)
                continue
            if st & 4:
                self._pending = 0
                raise RuntimeError("Z-MoE: the plan's cut table was made for another grid; y is incomplete")
            if st == 8 and self._pending == 1:  # half-precision slab: a sum was not finite (a partial beyond the format's
                # range, or the result itself): this call again with fp32 partials, into the same y
                self.flags[0] = 0
                self._pending = 0
                x, y, g, direct, lmask = self._last
                if self._wide is None:
                    # (its work buffers come from the caller's allocator too)
                    self._wide = ZMoe(replace(self.cfg, slab_f16=False, slab_bf16=False, slab_q15=False), share=self, alloc=self.alloc)
                self._wide._wptr = (*self._wptr[:3], self.s2.data_ptr()) if self.cfg.CS else self._wptr  # (slab_cs: the fp32 build reads the unfolded scales)
                ids, tw, mask = (direct[0], direct[1], lmask) if direct is not None else self._route
                self.wide_fallbacks += 1
                self._wide(x, ids, tw, g=g, y=y, expert_mask=mask, check=True, _dedup=direct is None and self._route_dedup)
                self._stamp_ok = self._stamp
                return
            if self._pending != 1 or attempt == 2:
                break
            self.flags[0] = 0
            self._pending = 0
            x, y, g, direct, mask = self._last
            if st & 2:  # the direct plan does not apply (an expert with more than BM rows): the sorter path
                self.fallbacks += 1
                self.plan(*direct, expert_mask=mask, g=g)
                direct = None
            else:
                self.retries += 1
                self._backoff(attempt)
            self.compute(x, y, g, direct, mask)
            attempt += 1
        if st & 2:
            self._pending = 0
            raise RuntimeError("Z-MoE: unchecked direct-plan launches with an expert of more than BM rows; y is incomplete (use direct=False)")
        if st == 8:
            n, self._pending = self._pending, 0
            raise RuntimeError(f"Z-MoE: a half-precision slab held a non-finite sum in one of {n} unchecked launches; y of that launch is not finite (status word left set)")
        n = self._pending
        self._pending = 0
        raise RuntimeError(
            f"Z-MoE: a flag wait hit the {self.cfg.deadline_s} s deadline; y is incomplete "
            f"({n} unchecked launches on this op, {self.retries} relaunches so far; status word left set)"
        )

    def __call__(self, x, topk_ids, topk_w, g=None, y=None, expert_mask=None, check=None, direct=None, _dedup=False):
        M = x.shape[0]
        topk_ids, topk_w = _route_tensors(topk_ids, topk_w)
        if self._defer:  # launches made with check="next": their status, before anything of this call runs
            self._defer = False
            self.finish()
        self._buffers(M, self.cfg.CUS if g is None else g)
        if y is None:
            y = torch.empty((M, self.cfg.H), dtype=torch.bfloat16, device=self.dev)
        if direct is None:
            direct = (ZMoe.direct and topk_ids.dtype == torch.int32 and topk_w.dtype == torch.float32
                      and topk_ids.is_contiguous() and topk_w.is_contiguous())  # fmt: skip
        if direct and self.cfg.direct_ok(M) and not _dedup:
            self.compute(x, y, g, (topk_ids, topk_w), expert_mask)
        else:  # (_dedup, finish() only: topk_w has the weights of duplicate expert ids added up; the sorter path)
            self.plan(topk_ids, topk_w, expert_mask, g, dedup=_dedup)
            self.compute(x, y, g, None, expert_mask)
        if check is None:
            check = ZMoe.check
        if check == "next":
            self._defer = True
        elif check:
            self.finish()
        return y
