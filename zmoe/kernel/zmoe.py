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

The file, in order, with the chapter of docs/ that explains each part in brackets:
  constants, ZMoeConfig        the layouts of the buffers and of LDS; every switch of a build with its default and
                               what was measured [03-the-kernel.md; what stayed off: 07-what-did-not-work.md]
  the schedule, host helpers   xcd_rank, unit_range, writers [02-the-idea.md]; preshuffle_weights; cs_tables (channel
                               exponents), _pack_half, _widen2 (the half-size slab formats) [03-the-kernel.md]
  compile_zmoe                 the compute kernel: the direct plans, make_sweep, make_phases, the reducers (make_tail)
                               [03-the-kernel.md; where its time goes: 04-where-the-time-goes.md]
  compile_plan_tail            the plan kernels: the plan tail and zmoe_plan1 [02-the-idea.md]
  compile_lock_sort            the sorter of lock-step row pieces, ZMoeConfig.lock_on [03-the-kernel.md]
  compile_only                 every kernel of a build without a launch, for the static checks [09-reproduce.md]
  grid_slices, grid_rule,      the host views of the cut: the device's arithmetic in Python integers
  schedule                     [02-the-idea.md]
  class ZMoe                   one build on the host: buffers, plan(), compute(), finish().  Callers use ZMoeOp in
                               kernel/op.py or the torch module [05-using-it.md].
"""

from __future__ import annotations

import inspect
import random
import time
import types
from dataclasses import dataclass, replace

import torch

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import Int32 as i32
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.expr.primitive import const_expr
from flydsl.expr.rocdl.experimental import sched_agpr, sched_sgpr, sched_vgpr
from flydsl.expr.typing import T
from kernels.common.act import silu_mul_batch

from zmoe.kernel import cut as ZC
from zmoe.kernel import ktime
from zmoe.kernel import sorter as ZS
from zmoe.kernel.dsl import (
    AUX_NT,
    AUX_SC1,
    AUX_SYS,
    OOB,
    TICKS_PER_S,
    bld,
    bst,
    dma,
    dpp,
    lds_ld,
    lds_st,
    now,
    pack_bf16x2,
    raw,
    rsrc,
    uni,
    v4f,
    v4i,
    wait_lgkm0,
    xcc_id,
)

T_WAIT_END = ktime.T_AUX0  # stamp slot: end of the reducers' flag wait
C = 64  # neurons per unit
LDS_LIMIT = 163840
FLAG_STRIDE = 128  # bytes between done flags (own line each); line 0 = status word, flag of rank r on line 1 + r
# Cache policies (data that crosses XCDs inside a launch takes sc1 stores and sc1 / nt loads: assumption (b) above)
AUXW = AUX_NT  # weight loads: streamed once, non-temporal
AUXS = AUX_SYS  # slab stores (sc0 sc1)
AUXR = AUX_NT  # the reducers' slab loads: non-temporal
AUXF = AUX_SC1  # flag stores and polls
PLAN_BYTES = 3072  # route plan (M <= 16): tables in LDS behind the weight ring: SR, RP, TE (256 dwords each)
PL_SR, PL_RP, PL_TE = 0, 1024, 2048
BIG = 0x7FFFFFFF
CUT_HDR = 4  # plan cut table (i32): [0] ranks that work, [1] the grid it was made for, [2] bit 0 count line used, bit 1 tiles of near-equal cost, [3] C;
#              then cut[0 .. g] (units), then per tile: first writer | writers << TW_SH
#              chain seams (ZMoeConfig.chain_on): cut[w] carries the kind of the cut in its top bits (ZC.CM_SH,
#              kernel/cut.py); a chain tile's word is (owner, 1)
EARLY_OFF = 64  # the early flag of rank r (chain seams: its part of its last tile is published), bytes behind its done flag


TW_SH = 20
CUT_OFF = 64  # the cut table starts this many bytes behind num_valid (a 23rd kernel argument for it cost the BM 128
#               timestamp build 68 B of private segment)


def cut_tw(g):  # dword offset of the per-tile writers
    return CUT_HDR + g + 1
# Token plan (M <= 256): LDS scratch at the start of the arena (chunk buffers / ring: no sweep is running
# when it is used) and one KiB of global memory per workgroup (cnt | first tile << 12 per expert).
DMAX = 256  # tokens: a lane per token; experts: a lane per expert
SC_BT = 0  # token -> 256-bit expert mask (32 B per token)
SC_S1 = DMAX * 32  # prefix sums: a dword per lane, then 16 group totals
SC_S2 = SC_S1 + 1024
SC_X = SC_S2 + 64  # the tile's (expert, tile of the expert, rows); +4: error word
SC_RP = SC_X + 16  # reducer: (tile | row << 16) of the token's K routes
SC_SR = SC_RP + 64  # the tile's rows -> tokens (up to 256 rows)
SC_C = SC_SR + 1024  # reducer: packed route counts, 16 B per lane, then 16 group totals
SC_C2 = SC_C + 4096
SC_DUMP = SC_C2 + 256  # 16 B per lane: stores of the lanes that have nothing to store
SC_END = SC_DUMP + 4096
PLAN_SLOT = 1024  # bytes of the per-workgroup plan table in global memory
# Expert mask of the direct plans: a bit per expert (1 = enabled), dwords behind the plan slots of `ps`
# (at XCDS * pcap * PLAN_SLOT), written by the host op when the mask tensor changes; all ones without a mask.


def mask_words(E):
    return max(8, (E + 31) // 32)
# Column-frontier reduction (ZMoeConfig.frontier): LDS scratch of a reducer (no sweep is running; above the token
# plan's scratch SC_END, below every build's ring end)
FR_PCA = 20480  # poll: a dword per lane (256), then at FR_PCB the 16 group minima and a dump cell
FR_PCB = FR_PCA + 1024
FR_CACHE = 32768  # the routes of a block of rows: FR_ENT bytes per (row, route):
FR_ENT = 32  #      [slab base lo, base hi (16 bits) | writers << 16, resource bytes, routing weight (fp32 bits)] [first slab index, writers, 0, 0]
PACK_BYTES = 4096 + 64  # "dp" sweep: 64 result cells of 16 B per wavefront, and a cell per wavefront for the lanes without one
LAX = 2  # operand chunk buffers in LDS: the chunk being read and the one being staged
_LAX = LAX
# One-launch plan (plan_one): sorter + plan tail as ONE kernel, a workgroup per expert and one for the cut table.
P1_STRIDE = 128  # bytes between the experts' count lines (own line each, as the done flags): [0] the plan's epoch, [1] rows of the expert
P1_MMAX = 32768  # tokens: a workgroup keeps a byte per token (the slot that names its expert) in LDS
P1_TMAX = 4096  # tiles: the table workgroup keeps a dword per tile (its real 16-row blocks) in LDS for the cut table
P1_S1 = 12800  # LDS: [0, 12800) is the scratch of the plan tail's cut tables; then the cells of the sums over the lanes
P1_S1B = P1_S1 + 1024  # (two dwords per lane: P1_S1, P1_S1B),
P1_S2 = P1_S1B + 1024  # 16 group cells of 8 B,
P1_X = P1_S2 + 128  # the poll word of the flag wait,
P1_DUMP = P1_X + 384  # 16 B per lane: stores of the lanes that have nothing to store,
P1_TN = P1_DUMP + 4096  # the tile table (the table workgroup),
P1_MESH = P1_TN + 4 * P1_TMAX  # the expert's token cells: a byte per token
P1_LDS = P1_MESH + P1_MMAX
P1_FAIL = 32  # status bit (host): the one-launch plan did not complete (a count flag was missing at the deadline)


SHADOW_S1 = ("st", "rd", "sc", "u2", "lw", "bw", "fl", "sp")  # ZMoeConfig.shadow of the default build
DPU_MARK = 14  # ZMoeConfig.kpass (debug build) with dpu: the slot of a piece record that says the piece took the dpu chain
# zmoe-final, zmoe-r11, zmoe-r13, zmoe-r13b, zmoe-r13c, zmoe-r14 and zmoe-r14b name the seven tagged states of this
# kernel, day 4 to day 8 of the work; the last is this file.  The default build of every state gives the output bits
# of zmoe-final in the 94 reference calls.  TAG_VALUES holds the values that the members switched on by default
# since then had in zmoe-final:
# ZMoeConfig(**TAG_VALUES, ..) and ZMoeOp(**TAG_VALUES, ..) are that kernel byte for byte, whatever the defaults.
# (shadow, slab_blk, frontier, plan_one: on by default since zmoe-r11.  nla: since zmoe-r13.  g1x, dp1: since
# zmoe-r13b, where the build has the gated chain.  dpu: since zmoe-r13c, where the build has its chain
# (ZMoeConfig.DPU).  hot_even: since zmoe-r14, where the build can lay a hot expert's rows evenly (the one-launch
# plan of the 32- and 64-row builds).  For each, the value in TAG_VALUES is the build of every earlier state.
# An older state is rebuilt by naming EVERY value that was switched on after it: hot_even=False alone is the kernel
# of zmoe-r13c; dpu=0, hot_even=False of zmoe-r13b; g1x=False, dp1=False, dpu=0, hot_even=False of zmoe-r13.)
TAG_VALUES = dict(shadow=(), slab_blk=False, frontier=False, plan_one=False, nla=False, g1x=False, dp1=False, dpu=0, hot_even=False)


@dataclass(frozen=True)
class ZMoeConfig:
    # One build of the kernel.  A feature that is off by default leaves the instructions of the default build as they
    # are, so every feature can be measured alone and taken out again.  A default of None is resolved in __post_init__.
    # The shape of the layer has no defaults: hidden width H, intermediate width I, experts E, experts per token K.
    H: int
    I: int  # noqa: E741
    E: int
    K: int
    BM: int = 16  # rows per tile
    w_dtype: str = "bf16"  # weights: "bf16", or "fp4" = MXFP4 (e2m1 codes, E8M0 scale per 32) -> bf16 in the kernel
    act: str = "silu"  # "silu": silu(gate) * up ; "mul": gate * up (exact-integer diagnostics)
    deadline_s: float = 2.0  # flag wait deadline -> status word 1 (ZMoe.finish relaunches / raises)
    backoff: bool = True  # HOST only (no kernel change), on by default: before a relaunch after a flag-wait deadline,
    #     ZMoe.finish() sleeps a random time, uniform in [0, backoff_ms) and twice that bound before the second relaunch
    #     of a call, drawn from a source private to the process (_backoff_draw).  Two processes on one GPU that met the
    #     deadline at the same instant then do not relaunch at the same instant.  A call that met no deadline never
    #     sleeps.
    backoff_ms: float = 40.0  # cfg.backoff: the bound of the first wait (about 40 x the longest launch of the two-process test);
    #     a value below 0 (or not a number) is refused with a ValueError in __post_init__
    ktime: bool = False  # debug build: per-workgroup timestamps (kernel/ktime.py) into the `dbg` buffer
    dump_h: bool = False  # debug build: copy the h of every piece from the scratch to the `dbg` buffer (op.hd)
    # Device parameters (MI355X: 8 XCDs of 32 CUs).  The schedule only uses them to spread ranks (any values are
    # correct); the deadlock argument assumes launch id -> XCD = id % XCDS and that an XCD starts its ids in order.
    XCDS: int = 8
    CUS: int = 256  # reducer cap: one workgroup per CU is always co-resident
    ksplit_on: bool = False  # K split of the one-unit gate / up pass (see `ksplit` below); off by default
    # Grid rule: what a workgroup that crosses a tile boundary costs, in tile stream times.  24 (default) is
    # fitted on DeepSeek-V3 (I = 2048).  None: 24 x 2048 / I for smaller I (a crossing costs a slab of rows x H, a set
    # of D prologues and a gate / up restart, none of which shrinks with I, while the stream time of a tile is
    # proportional to I; on the TP8 shard of DeepSeek-V3, I = 256, it removes a 21 % loss at M 64).  Not the default:
    # it changes the bits for every I < 2048 and measured +4.5 .. +7.6 % on Qwen3 (I = 1536) at two points.
    SEAM: int | None = 24
    pass_cut: bool = False  # pass-aligned cut of the direct plan (see `pcut`); off by default, in the preset `fast`
    # Chain seams; off by default.  A tile that is cut between workgroups may keep ONE down projection and
    # ONE slab: every workgroup computes gate / up and the activation of its own units and publishes h; the tile's
    # owner (named by the plan) waits for the others' EARLY flags in front of its down projection over all of the
    # tile's neurons.  It bends "each neuron a complete chain" on such tiles (gate / up on one workgroup, down on the
    # owner) and puts a flag wait in front of an owner's down projection: that is why it is not the default.
    # Sorter plan only; the plan kernel decides per TILE (kernel/cut.py: chain seams where its model says the owner
    # does not have to wait, K seams elsewhere; a K seam is the ordinary cut, where each piece runs its own down
    # projection into its own slab).  The owner is the LAST rank of the tile.
    # Liveness: a workgroup sets its early flag behind its first piece (gate / up only) and in front of everything it
    # could wait for, so the flag depends on nothing but that workgroup being dispatched: the wait graph has depth 1.
    # With g <= CUS every workgroup is resident.  Above: an owner only waits for LOWER ranks; ranks rise with the
    # launch id inside an XCD and with the XCD (xcd_rank), so an awaited rank is an earlier launch id of the owner's
    # XCD or a rank of a lower XCD.  By induction over the XCDs and, inside one, over the launch ids, every worker
    # finishes its work: a CU is only held for good by a waiting reducer, the reducers of an XCD are its last launch
    # ids and at most CUS / XCDS of them, so the lowest unfinished worker of an XCD always has a CU.
    # Measured on the first system, real prefill, of the default: 0.998 at M 512, 0.987 at M 1024, 0.994 at M 2048,
    # 0.959 at M 4096, 0.974 at M 8192.
    chain_on: bool = False
    stall: tuple = ()  # debug build (liveness tests): (m, r, us): the ranks = r mod m sleep us microseconds before they work;
    #                    (m, r, us, d): the ranks w with (w // d) mod m = r (d = 32 at g 256: whole XCDs)
    # Half-precision pair-packed slab; all three OFF by default: the partials are then fp32.  The D
    # epilogue rounds the fp32 accumulators of two adjacent 16-column blocks to 8 half-precision values and publishes
    # them with ONE 16 B store per lane; a reducer lane widens one 16 B load back to fp32 for two output quads and sums
    # in fp32 in the same fixed order.  Halves the slab bytes and the
    # reducers' loads.  It changes the result: every partial (one per route and writer) is rounded before the sum.
    #   slab_f16:  IEEE half (11 significant bits for 6.1e-5 <= |partial| <= 65504; below that an absolute step of
    #              6e-8).  A partial above the range becomes an infinity in the slab.  The reducers check their fp32
    #              sums: one that is not finite, or a share of y whose largest magnitude is below 2^-10, sets status
    #              bit 8 and ZMoe.finish() recomputes that call with the fp32-slab build (ZMoe.wide_fallbacks): the
    #              format's range is never left silently.  Outputs that live outside that window make every call
    #              a fallback (two launches): do not switch it on for such a layer.  Measured: 100 of the 350 rows of
    #              the correctness matrix fail with it (docs/07-what-did-not-work.md).
    #   slab_bf16: bf16 (8 significant bits, the range of fp32; the non-finite check is kept).
    #   slab_q15:  block floating point: the 8 values of a slot share one 8-bit exponent and keep signed 15-bit
    #              integers (13 to 14 bits on the largest of the 8, the same absolute step on the others); the whole
    #              range of fp32, so no window; the non-finite check is kept.  The format of the preset `fast`.
    slab_f16: bool = False
    slab_bf16: bool = False
    slab_q15: bool = False
    # Register budget of the sweeps: the accumulators' initial zero comes from ONE scalar register (a value the
    # compiler cannot fold) instead of a constant per accumulator.  A constant start value of a loop-carried
    # accumulator is materialized in a VGPR in front of the loop and copied into its AGPR at the end of that block:
    # 4 NA VGPRs are live at once (256 for 64 accumulators), every value that lives across the sweep is pushed out of
    # the VGPRs for good (the "about 25 long-lived per-lane vectors" parked in the 32 free AGPRs, in scratch memory
    # when those run out), and the builds with an optional feature spill.  Same results bit for bit; only the
    # registers and the instructions around the sweeps change.
    # None (default): on for the builds that need it (chain_on, the half-precision slabs), off otherwise, so that the
    # instructions of the default build stay as they were.  None is also ON in the MXFP4 build of tile height 64 whose
    # slab stores are paired (slab_blk "pr", the default): without it that build has 4 VGPR spills / 20 B of scratch in
    # the hot loops (stamped: 8 / 36 B), with it none (stamped: none), same bits, held 0.998 / 1.000 / 1.002 of the
    # spilling build at M 1024 balanced / uniform, M 768 real (system B, one run, A/A 1.000 / 1.000 / 0.999).  Leaving
    # the paired slab out there instead costs 1.3-1.5 %, 0.9-1.1 % and 0.2-0.4 % at those points.  No argument gaps
    # come with it (GAP reads the field).  zreg=False is the build without it; with slab_blk=False (TAG_VALUES)
    # nothing changes.
    zreg: bool | None = None
    # Tile heights fitted to the grid on the device (see `fit` below); off by default.  Not with chain_on.  Measured on
    # the first system, of the default: 0.957 at M 300 real, 0.971 at M 256 uniform, 0.973 / 0.977 at M 2048 / 1024
    # balanced, 0.991 - 0.996 at M 256, 768 and 1024 real, every other point 0.998 - 1.003; y changes its last bits in
    # the calls where the default cuts tiles between workgroups and the fit does not.
    fit_on: bool = False
    # Kernel-argument gaps: an unused 8-byte argument behind every argument of the compute kernel, so that
    # no two argument loads are adjacent and LLVM cannot merge them into one wide scalar register (s_load_dwordx4 /
    # x8 / x16).  A merged register whose arguments die at different places was split by the register allocator with a
    # partial copy and then spilled whole into the slot its other arguments are reloaded from
    # (llvm/llvm-project#225054): two builds faulted on an address made from a kernel argument that was never stored.
    # The detector zmoe/kernel/checks/halfcopy.py finds that pattern in the final ISA.  Same results bit for bit; only
    # the argument block and the register assignment change.  None (default): on for every build with one of the
    # features of GAP switched on, off for the default build, whose instructions stay as they are (its seven builds
    # pass the detector).
    arg_gap: bool | None = None
    zpin: bool = False  # debug build: with zreg, the zero from a strictly pinned constant (`sched_sgpr(0)`, the form
    #                     that faulted at tile height 16 with slab_f16 and arg_gap = False); same results.
    #                     A build that can fault: run it on a GPU of your own, never on one that others share.
    # Precondition check: the K expert ids of a token must be distinct.  FlyDSL's sorter keeps ONE row per
    # (token, expert): of the routes of a token that name the same expert only the last slot gets a row, the weights
    # of the others were lost and y was wrong with status 0.  With dup_check the plan kernel (the tiny launch behind
    # the sorter; the compute kernel is not touched) also looks at the route of every lane: a route to an enabled
    # expert that an EARLIER slot of its token names too stores the plan's stamp into the second dword of the status
    # line (plain store).  ZMoe.finish() then computes that call again with the duplicates' weights added up (the
    # same sum: the routes of one token to one expert differ only in their weight), or raises when it cannot.  The
    # direct plans need nothing: the route plan gives every route a row, the token plan already refuses duplicates
    # (status 2 -> the sorter path).  True by default; False: the plan kernel without the check.
    dup_check: bool = True
    # Shared GPU: the number of Z-MoE launches that may be co-resident on the device (other processes, or other
    # streams with ZMoe.serialize off).  1 (default): the reducers are the last min(g, CUS, lines) launch ids:
    # with g <= CUS EVERY workgroup then waits for all the others while it holds its CU, so two such launches that each
    # got a part of the CUs wait for each other until the deadline (measured: the op relaunches, 2 s later).
    # N > 1: at most CUS / XCDS / N - 1 reducers per XCD (see `rcap`): the waiting reducers of N launches can then never
    # fill an XCD, every other workgroup exits behind its flag, so every workgroup of every launch gets a CU: no
    # deadline by construction (it assumes launch id -> XCD = id % XCDS, and nothing about the order in which an XCD
    # starts its ids).  It costs the reduction its width (fewer workgroups sum y) and changes the bits of y like
    # another grid size does.  Not with chain_on (an owner waits while it holds a CU).
    share_n: int = 1
    # Equal-TIME shares; all three OFF by default.  Measured at 4,096 balanced tokens on the first system with all
    # three on: the spread of busy time over the workgroups goes from 6.5 - 11.7 % to 4.1 - 5.6 %, never to 3 %, and
    # the call is 1.2 - 3.9 % slower (docs/07-what-did-not-work.md).
    #   bal_on: the plan kernel weights the ideal cut of every rank by the factor of the XCD it runs on (8 words
    #           of device memory, ZMoe.bal; kernel/cut.py bal_*): rank = launch id (rotated), x_w = C A(w) / A(ge).
    #           Needs chain_on (a cut that leaves a tile boundary is a chain seam) and replaces the count line (the
    #           cost line on which every tile has the same length: whole tiles, no seam) and the aligned grid of the
    #           sorter plan by the cut by work.  With all factors equal it bends nothing more than chain_on does.
    #           WHERE THE FACTORS COME FROM is what bends the design: written once by the host (a
    #           table of 8 numbers), or
    #   bal_fb: every workgroup stores its busy time (kernel entry .. end of its work, one word, plain store) and the
    #           plan kernel of the NEXT call reduces those words to 8 XCD means and moves the factors (previous-launch
    #           feedback: state kept between calls).  Without bal_on only the word is stored (to measure its cost).
    #   bal_col (with bal_on): column seams (kernel/cut.py col_cut).  A cut that lies in the lump of a tile (the part
    #           of the cost line that is the tile's down projection) splits that projection by OUTPUT COLUMN PASSES:
    #           the rank in front runs gate / up of the whole tile and the first passes, the rank behind the last k,
    #           behind the early flag of the rank in front, into the same slab.  The rotation then puts every cut of a
    #           one-tile-per-rank call into a lump: no gate / up pass is broken.  It bends "each neuron a complete
    #           chain" further than chain_on: the down projection of ONE neuron is then computed by two workgroups
    #           (disjoint output columns).
    bal_on: bool = False
    bal_fb: bool = False
    bal_col: bool = False
    # Lock-step row pieces; off by default, part of the preset `fast` in the 64-row build.  Sorter plan only.  On real
    # prefill routing a few experts hold several shares of work each; the cut by work puts K seams into their tiles
    # (every rank of such a tile streams the expert's weights from another unit on and writes its own slab).  With
    # lock_on such a HOT expert is cut BY ROWS instead, into k whole pieces of about one share (whole 16-row blocks),
    # each an ordinary tile with fewer rows on a rank of its own; the k ranks are consecutive (one XCD: xcd_rank) and
    # do nothing else, so they all start the same weight stream at t = 0.  Everything else stays on a cold line that
    # is cut by work over the other ranks.  The rule (kernel/cut.py) is evaluated ON THE DEVICE from the experts' row
    # counts: sums, prefix sums and selects, no search, nothing from the host.  It needs a sorter that lays a hot
    # expert's pieces as tiles of their own: the scatter kernel of the sorter is replaced by compile_lock_sort (the
    # count kernels of FlyDSL's sorter are used as they are), and the plan tail cuts the cold line behind the hot
    # ranks.  The COMPUTE kernel is the default build's, instruction for instruction: a row piece is a tile.  The rule
    # returns the default plan (same tables, same bits of y) wherever a share is above one full tile or below one
    # 16-row block, where the default takes the count line or the aligned grid, and on balanced / uniform routing.
    # Not with chain_on, fit_on, bal_on (other plan tails).  BM 16 builds have no row pieces (lock_on does nothing).
    lock_on: bool = False
    # Wavefront synchronization fixes (shared GPU).  All True by default; False rebuilds the kernel without the fix
    # at that place (the regression tests need the faulty kernel).
    #   sr_sync: token plan (direct = 2): a barrier between the workgroup's reads of the tile's row -> token table
    #            (SC_SR, LDS scratch that lies INSIDE the ring / chunk buffers) and the first asynchronous loads of the
    #            piece's sweeps.  Without it a wavefront that is ahead issues loads into LDS over the table while a
    #            wavefront that is behind has not read it yet: that wavefront takes weight bytes for token ids (rows
    #            become padding: no h, no slab stores) and the tile's rows are wrong in y with status 0.
    #            Also the route plan (direct = 1): a barrier behind the read of its error word (first chunk buffer).
    sr_sync: bool = True
    #   ring_sync: bf16 weights (the sweeps that read a ring slot at the end of the K step before): s_waitcnt
    #            lgkmcnt(0) behind the reads of the slot.  The slot is refilled by the asynchronous loads the next K
    #            step issues; the compiler places the first of them in front of its own wait for the reads, and an
    #            LDS read that is still in flight returns what a younger asynchronous load into LDS wrote (zeros at
    #            once when that load is out of range).  Measured next to another process: one K step of the gate
    #            weights of 16 neurons missing, y off by a few bf16 ulp, status 0, in 45 % of the launches.
    ring_sync: bool = True
    # The MXFP4 sweeps and the plan scratch.  Before this flag the MXFP4 builds were free of the read / load
    # race of ring_sync only through where the compiler put its own lgkmcnt waits (in front of the first use of a
    # read).  With lds_sync the order is in the source: an LDS read is complete (s_waitcnt lgkmcnt(0)) before the
    # sweep issues the next asynchronous load into LDS, with ONE exception that needs none: the operand of the sub-steps
    # 1 .. 3 of the chunk being read (the chunk buffer; the loads issued meanwhile go to the ring, and the buffer is
    # staged again only behind the explicit wait + barrier of the K-step boundary).  Three waits:
    #   - behind the read-ahead of a K step (the ring slot of the next step, its scales, the operand of its sub-step 0):
    #     the slot is refilled by the first loads of the next step;
    #   - behind the read of the first chunk's operand at the start of a pass;
    #   - behind the reads of a piece's rows -> tokens (direct plans; dead reads on the sorter path) in front of the
    #     first loads of the piece.
    # True by default; False rebuilds the kernel without these waits (regression tests, cost measurements).
    # zmoe/kernel/checks/ldschk.py checks the final ISA of every default build: no asynchronous load into LDS is
    # issued with a read of a ring slot, a scale word or a table still pending.
    lds_sync: bool = True
    # Debug build: wavefront skew.  (mask, us, sites): the wavefronts v with bit v of `mask` set sleep `us`
    # microseconds at every named site (see `skew` in compile_zmoe).  On an idle GPU the four wavefronts of a
    # workgroup run within a few instructions of each other, so a missing barrier never shows; next to another
    # process's wavefronts on the CU they do not.  The skew makes such a race deterministic on an idle GPU.
    #   Sites: "sr" (in front of the token reads of a token-plan piece); behind every barrier: "p" plan, "s" sweeps,
    #   "e" epilogue, "g" gate / up -> down, "d" drain, "r" reduction; "k": the end of every K step of an MXFP4
    #   sweep (behind its read-ahead, in front of the wait of lds_sync) and the start of a pass behind its first operand read.
    wskew: tuple = ()
    xdbg: tuple = ()  # debug builds of the sweeps: "w0", "lg" (bf16), "zap", "zapb" (MXFP4); see compile_zmoe
    #                   Some values leave a wait or a barrier out on purpose, to show that a test can fail.  Such a
    #                   build can return wrong results or fault: never launch it on a GPU that others share.
    # The shadow schedule (docs/03-the-kernel.md): instruction placement in the MXFP4 sweeps, so that what is not an
    # MFMA runs in the shadow of one (a wavefront issues an MFMA every 16 ticks at best; an MFMA that follows another
    # one waits 12 ticks at issue).  A tuple of features; () is the schedule of zmoe-final, byte for byte.  The outputs
    # do not depend on it.
    #   "st": the operand loads of the next chunk (one per row block, all issued back to back behind the K-step barrier
    #         in zmoe-final: the 5th .. 8th of them stall 110-160 ticks at issue with the matrix unit idle) are spread
    #         evenly over the MFMAs between the barrier and the end of the step, each behind an explicit s_waitcnt
    #         lgkmcnt(0) (rule R2 of zmoe/kernel/checks/ldschk.py: nothing is pending at a load into a chunk buffer).
    #   "rd": the LDS reads of the operand of the next sub-step (and of sub-step 0 of the next chunk) are issued one
    #         per MFMA over the slot in front of their use instead of all behind one slot.
    #         Tiles of fewer than 4 row blocks (a slot of fewer than 4 MFMAs does not cover the latency of a read):
    #         one slot earlier, as in zmoe-final.
    #   "re": (with "rd") the reads go one slot earlier (over the last but one slot of the sub-step) at every tile
    #         height, so that they are complete at the s_waitcnt lgkmcnt(0) in front of the K-step barrier; sub-step 0
    #         of the next chunk: two reads behind each of the first MFMAs of the last slot.  Measured slower at
    #         4,096 balanced tokens (0.917 against 0.910 of zmoe-final, interleaved calls, first system): not in the set.
    #   "sc": scalar / vector bookkeeping in the shadow.  What a K step computes for its loads (the step of the chain
    #         of passes LA ahead, its range masks, the scale fetch mask, the staging mask) is cut into pieces of a few
    #         instructions; one piece is emitted behind each MFMA that is followed directly by another MFMA.  The ring
    #         loads of the step start a few slots later (they wait for those pieces).  The scale factor of a fragment
    #         (shift, mask) is computed two slots in front of its first upconvert instead of in front of it.
    # What the compiler still kept between MFMAs after that; all need "st", "rd", "sc":
    #   "u2": the INTERIOR K steps of a pass (those whose loads lie in whole chunks of the same pass) run in their own
    #         loop over PAIRS of steps: the ring slots and chunk buffers of a pair are loop invariants (no rotation
    #         copies at the back edge), the parity of a K step is a constant (the scale dword of a pair is fetched,
    #         read and shifted once; no merge), the loop counter is 32 bit (a plain `for` with implicit state instead
    #         of `range(.., init=)`, whose index is 64 bit), the offsets of the loads are a loop invariant plus the
    #         counter (no wrap to the next pass, no range or unit masks), and the first operand and the first two
    #         scale factors of a step are made over the last slots of the step before it (loop-carried) instead of in
    #         front of its first MFMA.  The other steps of a pass (in front of an odd first step, the last LA, a
    #         partial last chunk) and the masked remainder passes run the general K step.
    #   "bw": (with "u2") the LDS reads of the LAST sub-step's operand one slot earlier: they are complete at the wait in
    #         front of the K-step barrier (measured: that wait is 55 ticks behind reads 1-8 MFMAs old).
    #   "sp": (with "u2", tiles of 8 row blocks) a stage load's wait, the load and the ring read of its slot behind three
    #         different MFMAs instead of all between two slots.
    #   "fl": (with "u2") the first stage load behind the first MFMA behind the K-step barrier instead of in front of it.
    #   "lw": (with "u2") the wait for a step's read-ahead two slots in front of the next step's first load instead of at
    #         the step's end, where it stalls 36 - 56 ticks behind the last two reads (measured).
    # Measured at 4,096 balanced tokens (thread trace, first system): gate / up 4565 -> 4376 ("u2") -> 4197 - 4205 ticks
    # per K step with "lw", "bw", "fl" (and "sp"); down 4757 -> 4489 -> 4362 - 4395 without, 4311 - 4336 with "sp".
    # DEFAULT since zmoe-r11: None = the whole set (SHADOW_S1 = st, rd, sc, u2, lw, bw, fl, sp).  shadow=() is the
    # schedule of zmoe-final.
    shadow: tuple | None = None
    # Debug build: N `s_nop 0` (4 ticks each) behind the K-step barrier of every MXFP4 sweep that has one (the
    # read-ahead form: two or more fragments per wavefront), i.e. 4 N ticks per K step in which no MFMA is in flight
    # (the wait and the barrier in front are longer than an MFMA's 16 ticks) and nothing else changes: idle
    # matrix-unit ticks at a known dose.  0 (default): nothing is emitted.
    pad: int = 0
    # The layout of the slab.  False / (): the row-major slab of zmoe-final.  True: the measured set ("sl32", "pr").
    # A tuple: the features named (ablations).  y is bit-identical with every set: the reducers read the same values
    # and sum them in the same fixed order.
    # What it rests on (measured, thread traces of 4,096 balanced tokens): a slab store of the row-major slab is 16
    # pieces of 64 B, H x 4 = 28,672 B apart, each HALF of a 128 B line: 382 ticks of issue stall per store.  A store
    # of 8 whole lines costs 220-236 ticks (256 CUs storing at once), and a reducer load of 16 half lines costs
    # 2.27 x one of 8 whole lines, adjacent or not.  So both sides must move whole lines:
    #   "sl32": row records of 128 B: slab[writer][16-row block][pair of 16-column blocks][row][32 columns].  A reducer
    #           lane reads its quad at (pair) x 2 KiB + (row % 16) x 128 B: whole lines, 2 KiB apart.
    #   "pr":   (with "sl32") the two stores of a pair of column blocks carry rows 0 .. 7 and rows 8 .. 15 of BOTH
    #           blocks: each ONE contiguous KiB of 8 whole lines.  The accumulators of the two blocks trade the upper half
    #           of every 16-lane row (one v_mov_b32_dpp per dword: row_shr:8 / row_shl:8 under a bank mask; 10 vector
    #           instructions per store).  Of the build with the shadow schedule alone (first system, 96 + 144 calls per
    #           op and point): 4,096 balanced tokens 0.975 / 0.979, M 2048 real prefill 0.961 / 0.960, M 1024 uniform
    #           1.000 / 0.998, M 64 real decode 0.993 / 0.994.  Pair-packed half slabs: the stores of two adjacent slots
    #           in the same way (no gain measured there: the conversions already pace the stores; q15 + this 1.008 /
    #           0.997 of q15 alone).
    # Measured slower or without effect, kept as ablations (docs/07-what-did-not-work.md):
    #   "sl":   records of 64 B, slab[..][16-row block][16-column block][row][16 columns]: one store = one contiguous
    #           KiB without any lane move, but the reducers read half lines: 4,096 balanced tokens 1.030, with q15
    #           1.033.
    #   "sl64": records of 256 B (stores of half lines, as "sl32" without "pr": 1.007 / 1.017).
    #   "hk":   h scratch K32-group-major, h[K32 group][row][64 B]: the down sweep's operand load of a row block is one
    #           contiguous KiB instead of 16 pieces of 64 B, I x 2 = 4096 B apart.  h stores 69 -> 29 ticks; on top of
    #           "pr": 4,096 balanced tokens -0.3 %, M 2048 real +0.6 .. +0.9 %.
    # Measured and removed again: "b2" (the last K step of a D pass behind its loop, half of the stores behind its
    # last MFMAs: they stall at issue there as behind the loop, 1.019), "nts" / "pl" (the paired stores as nt sc1, or
    # plain with one buffer_wbl2 in front of the flag: 0.990 / 0.991 against 0.980).
    # DEFAULT since zmoe-r11: None = True.  slab_blk=False is the row-major slab of zmoe-final.
    slab_blk: bool | tuple | None = None
    # Debug build (with ktime): per-PIECE stamps into a second region of the `dbg` buffer, behind the g
    # workgroup records: record (st + w) (= the slab index of the piece) of 16 i64: slot 15 = the end of the piece's gate /
    # up passes (behind their barrier), slot p < 15 = the end of the epilogue of down pass p (its slab stores are issued).
    # One clock read and two stores per pass, outside the K loop.  Same results; the instructions around the passes change.
    kpass: bool = False
    # The down phase of a piece of ONE unit of a tile with ONE real row (the "dp" sweep; M 1 decode at the rule's
    # grid: the calls of the gated one-unit chain) as ONE chain of its column passes.  Default (None, since
    # zmoe-r13b): on where the build has the gated chain (NLG), else False.  dp1=True NEEDS the gated chain (asserted
    # in __post_init__): the form for a build without it is not built.  The weights and scale dwords of a pass are
    # loaded straight into registers (the same bytes the ring slot held), two passes ahead; pass 0's go out in front
    # of the h store of the gate / up pass, behind its last K step; h of row 0 is loaded once, by every wavefront for
    # itself.  Nothing of a pass but its pack (private cells) is in LDS: no barrier, no lgkm drain and no progress
    # store between the column groups (a sorter-plan piece is published complete, as every piece is, by what follows
    # it).  The same loads, upconverts and MFMAs per accumulator in the same K order: OUTPUT BITS IDENTICAL.
    # Measured together with g1x: M 1 decode 0.87 synchronized / 0.83 queued of zmoe-r13.
    dp1: bool | None = None
    # COLUMN-FRONTIER REDUCTION; on by default since zmoe-r11 (see the end of this comment).  The plain reducers wait
    # for the done flag of every worker, so a call ends at its slowest workgroup plus a reduction that all the CUs
    # start together.  With `frontier`, in a sorter-plan call (M > 256; the direct plans of decode keep the plain
    # reducers and publish nothing: their shares are a row or less):
    #   writers: every piece (tile, writer) has a PROGRESS WORD (its own 128 B line of the flag buffer, behind the g flag
    #     lines: line pcap + 1 + slab index, slab index = tile + rank): (epoch << PBITS) | the 64-column groups of the
    #     piece's partial whose slab stores are complete.  One plain sc1 store by thread 0, OUTSIDE the K loops and behind
    #     waits the work has anyway (no new wait, no barrier, nothing in a K step):
    #       between the K loop of down pass p and its slab stores: the passes 0 .. p - 1 (their stores have returned for
    #         all four wavefronts: every K step of pass p waits for all but its own loads and ends at the K-step barrier).
    #         In front of the pass's own stores: the frontier then moves one store burst (about 15 us) earlier than
    #         behind them; the writer's down phase is the same either way and without the store (measured);
    #       behind the barrier of the NEXT piece's gate / up passes (s_waitcnt vmcnt(0) + barrier): the piece is complete;
    #       behind the drain of the workgroup: its last piece is complete.
    #   reducers: a workgroup that has finished its own work takes its token rows in blocks (up to NRB rows), makes the
    #     routes of a block in one go (a lane per route; kept in LDS), then loops: poll the progress words of the writers
    #     of the block's rows (one dword per lane and writer index; the minimum over the 256 lanes through LDS), sum the
    #     columns below the minimum that it has not summed yet, row by row, with the plain reducer's instructions and
    #     its order per output element (so y has the same bits), until the rows are complete.  It never waits while a
    #     column pass of all its writers is stored and not summed.  The poll loop holds a clock read (the deadline,
    #     which goes through the same LDS exchange so that the four wavefronts agree) and a sleep: its loads cannot be
    #     hoisted.
    # Shares stay equal and by arithmetic; the reduction is still the last thing a workgroup does; no atomics.
    # Liveness: a reducer waits for a SUBSET of what a plain reducer waits for (the workers that write its rows),
    # so the argument of the module docstring holds unchanged (the last R launch ids reduce).
    # Epoch: a progress word carries the launch counter above its count, so the op's counter wraps at EMAX (2^24 - 1
    # for H 7168) instead of 2^31 - 1; the wrap clears the flag lines AND the progress lines.
    # Not built for: chain seams / equal-time shares, fit_on, the half-precision slabs, bal_fb, dump_h.
    # MEASURED alone, on the first system: real prefill M 2048 / 4096: -4 to -5 % of the call (flag wait 10 - 13 % of
    # CU-time -> 2 - 3 %); decode: nothing changes; 4,096 balanced tokens: -5 us of the call in steady state
    # (the tail is 15 - 38 us shorter, the last end of work 11 - 31 us later); the criterion written before the build
    # (60 us at that point) is NOT met.
    # DEFAULT since zmoe-r11 (it gains with the slab of row records and the shadow schedule: held on system B):
    # None = True where the configuration can take it (no chain seams, fit_on, half-precision slab, bal_fb or dump_h,
    # and the route cache fits in LDS), else False.  frontier=False: the plain reducers of zmoe-final.
    frontier: bool | None = None
    # The plan of a sorter-plan call in ONE launch; on by default since zmoe-r11.  Without it such a call is FlyDSL's
    # sorter (two kernels up to 2048 tokens, four above), the plan tail and the compute kernel: four or six launches,
    # and 23 - 29 us of host time for the plan launches alone.  With plan_one the sorter and the plan tail are ONE
    # kernel (compile_plan_tail(one=True): zmoe_plan1), grid E + 1: workgroup e < E is expert e, workgroup E makes the
    # cut table.
    #   1. expert e, lane = token (4 per lane and iteration): the token's K ids; the slot that names expert e goes to a
    #      byte per token in LDS; the expert's rows are counted (per lane, then a sum over the lanes through LDS);
    #   2. thread 0 stores the count (plain sc1 store), waits for the store, then stores the plan's epoch to the
    #      expert's count line; every workgroup that has rows, and the table workgroup, polls the E count lines (one
    #      8 B load per lane = flag and count, as the reducers poll the done flags: no atomics) and sums the experts'
    #      padded rows in front of its own;
    #   3. the expert's rows are scattered from the LDS bytes in token order (a prefix sum over the lanes per 1024
    #      tokens): sorted_ids, sorted_w and the route's entry of rmeta; padding rows; the expert's tiles in sorted_e;
    #   4. the table workgroup: num_valid, the real 16-row blocks of every tile from the counts (a dword per tile in LDS)
    #      and the cut table with the code of the plan tail (its block heads come from that table instead of sorted_ids).
    # The duplicate check (dup_check) is part of step 1.  Every buffer the compute kernel reads is bit for bit what the
    # sorter + plan tail leave there (sorted_e: the global expert id) when the K ids of a token are distinct; a token
    # that names an expert twice gets its ONE row in the last such slot (FlyDSL's sorter: a slot that depends on its
    # kernel path), and the call is recomputed by dup_check as before.  The compute kernel is not touched.
    # A workgroup that waits holds its CU; nobody waits for the table workgroup.  Used only where all E expert
    # workgroups are co-resident and no other waiting launch can be (E <= CUS, share_n = 1, dup_check on; M <=
    # P1_MMAX); else, and after a plan whose flag wait hit the deadline (ZMoe.finish(): status bit P1_FAIL, the call
    # is planned again with the sorter's kernels), the separate launches.  Device data between workgroups: only the
    # count lines, sc1 stores and sc1 loads.
    # None = True (it applies where `P1` says).  plan_one=False: the launches of zmoe-final.
    plan_one: bool | None = None
    # The K steps of a NARROW gate / up pass sized by its bytes; off by default.  A K step has a fixed part (0.38 us:
    # barrier, waits, bookkeeping) that a pass of 1 or 2 units pays 56 times at H 7168 for 2 or 4 fragments per
    # wavefront.  With kbytes (MXFP4 builds whose ring slot holds 16 fragments: tile heights
    # 16 and 32; see `KB`) EVERY call sweeps such passes with the wavefronts splitting K, 8 fragments per wavefront:
    #   1 unit:  the K-split pass of `ksplit` (wavefront v: quarter v of K for the unit's 8 fragments; 14 K steps at H
    #            7168 instead of 56), for every call, not only for calls of at most CUS units;
    #   2 units: wavefronts 2 u, 2 u + 1 take the two HALVES of K for the 8 fragments of unit u (28 K steps of 8
    #            fragments instead of 56 of 4); the two partial sums meet in LDS before the activation, half 0 + half 1.
    # Wider passes (4, 8 units) are swept as in the default build (a 4-unit pass at 16 fragments per wavefront needs
    # private operand buffers for two K halves, which the LDS of these builds does not have).  Unlike `ksplit` the
    # other passes of the call are NOT summed in K quarters: h of a neuron then depends in its last bits on the width
    # of the pass that computes it, hence on the cut and the grid (y already does).  Same chain per neuron (one
    # workgroup, one pass); fp32 sums of K in another order: outputs differ from the default build's in the last bits.
    # kbytes="gate": the same build, but a call takes the K-split passes only when its plan gives a rank at
    # most two units: T <= 2 ge (units of the call, working ranks: `kb_gate`; arithmetic in the kernel on the two counts
    # the schedule already has: no table, no host decision).  Every other call runs the gate / up chain of the default
    # build (its passes, its bits).  kbytes=True keeps its meaning (the split in EVERY call).
    # kbytes="gate1": only when a rank holds ONE unit, T <= ge (the one-unit K-split pass alone; the two-unit pass is
    # the default build's).  Held on system B the two-unit split LOSES 2 - 3 % at M 2 on DeepSeek-V3.
    kbytes: bool | str = False
    # The weight ring of the NARROW gate / up remainder sweeps deeper (default: see the end of this comment).  A sweep
    # issues the loads of K step c + LA (and its quarter of operand chunk c + LAX) during step c and waits for step
    # c + 1 in front of that step's read-ahead: with LA = LAX = 2 a load has ONE K step to return.  A K step of a
    # 1- / 2- / 4-unit pass of a one-block tile is 8 / 16 / 32 MFMAs per wavefront (64 in an 8-unit pass), shorter than
    # the round trip (thread trace, M 64 decode: K step 1,336 / 1,604 / 2,329 ticks of which 495 / 378 / 286 at
    # s_waitcnt vmcnt; round trip of the load a stalled wait releases, p50: 1,576 / 1,672 / 2,370).  With nla the plain
    # remainder sweeps of 1, 2 and 4 units of one-block tiles (MXFP4; both plans: they share make_phases) take a ring
    # and chunk buffers of `nla_la` K steps in a private layout inside the build's LDS (slots of the sweep's own 2 n
    # fragments).  The same loads in the same order of K, the same sums: OUTPUT BITS IDENTICAL.  The 8-unit sweeps, the
    # K-split ("gk"), K-quarter ("qp") and down sweeps and every sweep of taller tiles are untouched.  True: 6 / 4 / 3
    # K steps for 1 / 2 / 4 units; a tuple (d1, d2, d4) sets them (2 or less: that sweep as the default build).
    # nla="gate1": a RUN-TIME choice.  The build holds the default's chain and a second chain whose
    # ONE-unit remainder sweep has the deep ring (6 K steps; 2- and 4-unit sweeps as the default); a call takes the second
    # one iff every rank holds at most one unit, T <= ge (`kb_gate(T, ge, 1)`: arithmetic on the two counts the schedule
    # already has; M 1 decode at the rule's grid), where all workgroups run the same narrow pass and the stream is not
    # full.  Every other call runs the passes of the default build.  Bits identical either way.  Not with ksplit_on /
    # kbytes.  (As a build-wide flag the deep ring only moves share between ranks at M 4 - 64:
    # docs/07-what-did-not-work.md.)
    # In front of the deep sweep's first loads the workgroup is drained (s_waitcnt vmcnt(0) + barrier, make_gchain): the
    # deep layout gives bytes of the default ring to other wavefronts, and a sweep of the default layout may have run
    # just before in the same workgroup (the down sweep of an earlier piece of the rank).
    # DEFAULT since zmoe-r13 (M 1 decode 0.957-0.959 of the build without it on systems A and B, nothing elsewhere,
    # the same output bits): None = "gate1" where the configuration can take it (a build with the gated chain: MXFP4
    # at tile heights 16 and 32; no ksplit_on, no kbytes), else False.  nla=False (TAG_VALUES; () is the same): the
    # build without it, the ISA of the default before it.
    nla: bool | tuple | str | None = None
    # The one-unit sweep of the gated chain of nla="gate1" (the gate / up pass of a call of one-unit pieces: M 1
    # decode) is bound by its instructions, not by the bytes (165 per K step on the listing, 75 scalar and 17 register
    # copies: the rotation of the ring slots and chunk buffers, the range selects of every
    # load).  With g1x that sweep has a ring and chunk buffers of 4 K steps and its INTERIOR K steps (every load of them
    # inside the pass, in whole chunks) run in a loop of 4 K steps per iteration: over an iteration the rotation is the
    # identity (the slots are loop invariants), the parity of a K step is a constant, the offsets of the loads are an
    # invariant plus the counter and nothing is masked.  The same loads into the same slots in the same order, the same
    # reads, the same MFMAs with the same operands in the same K order per accumulator: OUTPUT BITS IDENTICAL.  The last
    # 4 K steps of the pass (and a pass that starts at an odd K step) run the general K step.  Only in a build that has
    # the gated chain (nla="gate1"); elsewhere the flag changes nothing.  Default (None, since zmoe-r13b): on where the
    # build has the gated chain (NLG), else False; g1x=False (TAG_VALUES): the ring of 6 K steps of zmoe-r13.
    g1x: bool | None = None
    # The down phase of a small piece as ONE chain, for more than one unit.  DEFAULT since zmoe-r13c: None = 4 where
    # the build has the chain (ZMoeConfig.DPU: the MXFP4 build of height 16 with the gated chain and a direct plan;
    # its conditions are the chain's own assertions in make_sweep / make_phases), else 0.  dpu=0 (TAG_VALUES): off, as
    # in zmoe-r13b.  Measured with 4 against 0, held, by mean, systems A and B: M 2 decode 0.962-0.969 synchronized
    # and 0.951-0.961 queued, M 3 0.960-0.968 and 0.958-0.961, M 4 0.982-0.987 and 0.981-0.985; no other point slower
    # by more than 0.3 % beyond the run's resolution.
    # n = 4: in a direct-plan call (decode), a piece of u = 2 or 4
    # units that starts at a multiple of u (the slices of the grid rule: whole 128-wide K steps of the down sweep) takes
    # its ONE gate / up pass and then the chain: the plain "d" K steps of its column passes in a straight line.  A K
    # step's 16 weight fragments and 8 scale dwords are loaded straight into registers (72 VGPRs: the bytes the ring slot
    # held).  The registers of TWO K steps are live at most (144 VGPRs + 8; the two passes ahead of dp1 would be 216 at
    # u = 2 and 432 at u = 4): the loads of a K step are issued over the last sub-step of the step two before it, each
    # fragment into the registers that step's fragment frees, so a load is more than a whole K step ahead of its use; the
    # first K step's go out in front of the h store of the gate / up pass; h of the real rows is loaded once per piece,
    # by every wavefront for itself (16 VGPRs per K step).  No ring, no chunk buffer, no LDS at all: no barrier, no lgkm
    # wait and no progress store between the column passes (a direct-plan call publishes none).  The tile may have ANY
    # number of real rows (one row block: the build's height is 16): the calls of M 2 .. 4 end at their tiles of two
    # rows (measured: with one-row tiles only, the span of M 4 decode does not move).  Every other piece (other sizes,
    # odd offsets, sorter-plan calls, the one-unit calls of dp1) takes the path it has without the flag: decided per
    # piece by arithmetic, a call may mix both.  The same loads, upconverts and MFMAs per accumulator in the same K
    # order and the same slab stores: OUTPUT BITS IDENTICAL.  Only the MXFP4 build of height 16 with the default chain
    # (NLG) has it; every other build ignores the flag (ZMoeConfig.DPU = 0) and is the same ISA.
    # n = 8: also pieces of 8 units (4 K steps per pass: h of a K step is then loaded again in every pass, one K step
    # ahead, 32 VGPRs instead of 64; the chains of 2 and 4 units are those of dpu = 4, instruction for instruction).
    # A value that stays OFF.  Held, by mean, of the build with dpu=4, it gains where its chain runs (M 5 decode
    # 0.970-0.971, M 8 0.982-0.983) but SLOWS M 1 DECODE, whose calls take none of these chains: 1.0037 synchronized /
    # 1.0051 queued on system B, 1.0077 / 1.0101 on system A (a second measurement on A: 1.0055 / 1.0108): the
    # 46,434-line kernel (32,651 with dpu=4) costs the calls of the other chains (docs/07-what-did-not-work.md).
    # Debug build `kpass`: a piece that takes the chain writes its units (2 S) into slot 14 of its piece record, which
    # no pass stamps (builds of at most 14 column passes): the kernel's own word that the chain ran, piece by piece (a
    # device test reads it).  Only the debug build has the store.
    dpu: int | None = None
    # ONE switch for the faster variant of this kernel (docs/03-the-kernel.md); OFF by default.  fast=False (default):
    # the bit-stable kernel (its output bits over the 94 reference calls are those of zmoe-final).  fast=True: a PRESET
    # over existing fields, resolved here per build (`_fast_fields`); nothing that builds a kernel reads the flag
    # itself.
    # WHAT IT RESOLVES TO, per build (MXFP4 weights; bf16 weights: nothing, no timing exists there):
    #   16 rows   slab_q15 + slab_cs + pass_cut   the build whose calls plan by themselves (the direct plan, M <= 256)
    #   32 rows   slab_q15 + slab_cs              (M 257 - 512 on DeepSeek-V3)
    #   64 rows   slab_q15 + slab_cs + lock_on    (M 513 - 1024; E <= 256, no other plan tail named)
    #   128 rows  slab_q15 + slab_cs              (M >= 1025)
    #   slab_q15  the partials (one per route and writer) are stored as block floating point, half the bytes of fp32,
    #             and widened again by the reducers (see slab_q15 above);
    #   slab_cs   the channel exponents of that format (since zmoe-r14b; the field below): one power of two per
    #             (expert, output channel) from the row norms of the packed down projection, folded into a copy of its
    #             scales and undone by the reducers.  Wherever the preset has slab_q15 (not in a ktime build).
    #             ZMoeOp(fast=True) runs these builds only on weights that HAVE exponents; on weights of one scale it
    #             runs the preset with slab_cs off (THE OP'S LINE below);
    #   pass_cut  where the grid rule does not align a direct-plan call (129 .. 153 tiles on 256 workgroups) its
    #             shares are whole passes (`pcut`);
    #   lock_on   where a share lies between one 16-row block and a full tile and the default cuts by work, hot experts
    #             are cut by rows.
    # hot_even is NOT a field of the preset: the default build has it (below), and so has every build of fast=True.
    # Each field is its own.  One the caller NAMES keeps the caller's value: fast=True, slab_q15=False has fp32 partials
    # and the cuts (the exponents go with their format: neither); fast=True, slab_cs=False is the fast build of
    # zmoe-r14 (byte for byte, compute and plan kernels: 7 of 7 builds); fast=True, slab_cs=False, pass_cut=False,
    # lock_on=False is the build of slab_q15=True.  A build that cannot take a field is built without it (another slab
    # format or frontier=True named, a debug build with dump_h, an odd number of column blocks per pass).
    # THE OP'S LINE.  ZMoeOp(fast=True) runs these builds for the calls of M H > FAST_LINE CUS (FAST_LINE = 736 in
    # kernel/op.py: M >= 27 on DeepSeek-V3) and the build of fast=False below that (M <= 26: the default op's kernel
    # and bits).  The line is fast's own; an op with slab_q15=True named without the flag keeps M H > 512 CUS (M >= 19).
    # Why, held, by mean, real decode routing, fast / default: at M 19 - 23 q15 buys nothing and read 0.1 - 0.4 % SLOW
    # on system A (15 of 20 readings beyond their run's resolution; system B: a tie at M 19); at M 24 - 26 the fast
    # build (no real-decode call takes the cut there: 90 - 113 tiles) read 1.0002 - 1.0017 on A in 8 of 10 readings
    # (M 25: 1.0016 and 1.0017 on one set of draws, beyond those runs' resolution of 0.10 and 0.15 %) and 0.9988 -
    # 0.9998 on B; from M 27 up no reading is above 1 on either system (A | B: M 27 0.9975 - 0.9981 | 0.9968, M 32
    # 0.9960 | 0.9961).  What the line gives up: uniform routing at M 24 - 26 takes the pass-aligned cut (129 - 147
    # tiles) and was 3 - 5 % faster with the fast build (0.969, 0.953, 0.955 | 0.968, -, 0.957).  What it does not
    # cure: uniform routing at M 30 - 36 (154 - 185 tiles: above the cut's range, not aligned) reads up to 0.3 % SLOWER
    # than the default (M 30 1.0031; 0.9996 | 1.0025, M 32 1.0021; 1.0023 | 1.0005, M 36 1.0017 | 1.0004; M 40 level:
    # 1.0006 | 0.9998; from M 48 faster: 0.9987 | 0.9980): a line that avoids it would be M >= 41 - 48 and would give
    # up the real-decode gain of M 27 - 47 (0.2 - 0.7 %).  Fitted on 256 CUs: with CUS=128 one run on B read M 12 and
    # M 16 slow (1.004, 1.006) at an earlier line of M 10; not measured again.
    # BY THE WEIGHTS (since zmoe-r14b; kernel/op.py FAST_LINE_CS, FAST_LINE_OWN, _cs_word).  The op makes the channel
    # tables at its first call above FAST_LINE and picks its builds and its line by the word of their header.  Weights
    # of ONE SCALE (word 0: every test and timing point, the 15 layers of DeepSeek-V3 sampled below its last): the
    # builds of the preset WITHOUT slab_cs, from FAST_LINE on: the fast variant of zmoe-r14, its builds, bits
    # (84c25d0805248bac) and times.  Why not the build with the exponents there, whose bits are the same: next to the
    # pass-aligned cut (the 16-row build) its reducers cost on such weights what the layer's copy costs, 1.0092 -
    # 1.0095 at M 27 - 28 decode, 1.0078 at M 36, 1.0017 at M 64 (held, by mean, against the same build without
    # slab_cs; without the cut: 1.0003 - 1.0013; the cause and a cure that is NOT in this tree: the field slab_cs
    # below).  The LAYER has exponents (bit 1: the pattern of DeepSeek-V3's last layer): the builds with slab_cs from
    # M H > 1132 CUS on (M >= 41), the build of fast=False below; an expert has factors of its OWN (bit 0): from
    # M H > 1188 CUS on (M >= 43).  Held, by mean, real decode routing, the copy forced (slab_cs = 2 | 3) / default,
    # two sets of draws, B | A: the layer's M 30 1.0029; 1.0046 | 1.0032; 1.0060, M 33 1.0048 | 1.0052, M 34 1.0034 |
    # 1.0041, M 36 0.9968; 1.0000 | 0.9991; 1.0026, M 38 0.9977 | 0.9969, M 40 0.9979; 0.9986 | 1.0002; 0.9999, M 41
    # 0.9919 | 0.9918 (from there no reading above 1), M 64 0.962 | 0.964; the per-route copy M 40 1.0023; 1.0041 |
    # 1.0058; 1.0057, M 42 1.0063 | 1.0051, M 43 0.9863 | 0.9854 (from there none above 1), M 64 0.963 | 0.965.  What
    # such a layer gives up against weights of one scale: the gain of q15 at M 27 - 40 (27 - 42) and what the copy
    # costs above its line.
    # WHAT CHANGES: the format of the partials: each is rounded (15 bits and an exponent per 8 values) before the fp32
    # sum, hence the last bits of y; and ONLY in a call whose plan a cut changes: which workgroup writes which partial,
    # hence the order of the fp32 additions there.  The 94 reference calls hash to 84c25d0805248bac (q15 alone:
    # 0ec1c62d4e4e495a; the default: 405685edc9372bf9): 87 of them have the bits of q15 alone, the 7 others are the
    # calls whose plan changed (M 64 real decode at the rule's grid, 5: the cut; M 1024 real prefill, 2: the lock
    # rule), 12 (M 1 / 4 / 16) are the default's bits.  WHAT DOES NOT: one compute kernel and one launch, no atomics,
    # the algorithm (every neuron a complete chain on one workgroup, the reduction last), determinism (two calls give
    # equal bits).
    # TOLERANCE: holds where the output channels of a slab slot are of one scale; NOT in general.  The 8 values of a
    # q15 slot (4 adjacent output channels of a token row and the 4 at the same place of the paired 16-column block)
    # share ONE exponent, so the neighbors of a large channel take its step.  Measured (ONE channel of 7168 scaled by
    # 2^k in every expert; elements of a call outside the tolerance, default / fast): 8 x: fine (0 - 36 / 0 - 38: the
    # default's own, at most 4 more); 16 x: a few (0 - 7 / 0 - 9); 32 x: dozens (0 - 4 / 4 - 85); 64 x: hundreds
    # (0 - 6 / 21 - 497).  On weights that are i.i.d. per channel (the correctness matrix: 350 rows, PASS 238,
    # PASS(ties) 112, FAIL 0, all repeatable) the flag adds up to 0.05 tolerances.  The sampled real model (DeepSeek-V3
    # checkpoint, 72 experts of 16 layers, row norms of the down projection) stays within 4.45 x inside a slot in every
    # layer but the LAST, where it reaches 22 and 29 x (2 of 12 experts sampled, 5 and 4 slots of 896 at 16 x or more; none at 32 x).
    # WITH THE CHANNEL EXPONENTS (slab_cs, in the preset; its own comment below has every count), by the rule of the
    # correctness matrix per call, on synthetic weights and inputs; the default op fails it in none of these calls (and
    # once in a later set of 873 calls: M 512 real prefill, g 1, one channel x 2^7, 1 element, err / tol 4.79):
    #   ONE channel large, in every expert or every second       plain q15's loss is removed (elements outside that the
    #   (x 2^3 .. 2^33; zero rows, zero experts)                  default does not have, in 161 of the calls: q15
    #                                                             56,896, with the exponents 72), NOT every element:
    #                                                             the rule fails in 13 of 215 such calls (2 of 64, 3 of
    #                                                             73 and 8 of 78 in three sets of runs) by 1 - 5
    #                                                             elements: near-zero values of the large channel itself
    #                                                             (in one call four more, in ordinary columns);
    #   the row norms of DeepSeek-V3 layer 60 (the one real       the rule passes in 115 of 122 calls (86 of 89 with the
    #   pattern sampled)                                          field alone, 29 of 33 through ZMoeOp(fast=True)): 50
    #                                                             of 57 under an expert mask, 65 of 65 without; the 7
    #                                                             that fail have 1 - 3 elements outside that the default
    #                                                             does not have (err / tol 1.06 - 1.37).  In a later
    #                                                             set of 370 calls 369 pass; the one that fails is
    #                                                             WITHOUT a mask (M 2048 real prefill, g None, 1
    #                                                             element, err / tol 1.05), 84 of 84 masked calls pass:
    #                                                             the split by mask is the draws', not a property;
    #   channel scales that DIFFER PER EXPERT                     99.7 % of q15's outside elements go, 1 - 54 per call
    #                                                             can stay (the rule fails in 36 of 55 such calls);
    #   a channel that is large by ALIGNMENT of its row with      NOT SEEN (the exponent is made from row norms alone):
    #   the activations                                           the bits and the limits of q15 without exponents;
    #   real weights with real inputs                             NOT RUN.
    # So fast=True does NOT claim the default's tolerance on a layer with such channels: it removes the loss of plain
    # q15 on the pattern measured in the one real layer, to 1 - 3 elements of a call in 7 of 122 calls (1 of 370 in the
    # later set).
    # NO POINT SLOWER holds PER POINT (a point: 8 routing draws, held, by mean) at the points of the standard list, not
    # at uniform routing of M 30 - 36 (above), and NOT PER ROUTING: one routing of M 1024 real prefill that takes row
    # pieces (53 hot ranks) is 0.8 - 1.2 % SLOWER than q15 alone on system B (1.0121 and 1.0079 at a resolution of
    # 0.19 %; 0.9953 on system A); the four other routings with row pieces, held alone, gain 2.3 - 3.3 %.  A direct-plan
    # call that does not take the cut still pays about 0.06 % for carrying it (one routing of M 48 held alone: 0.18 %).
    # MEASURED, held, by mean, A | B.  q15 alone, fast / default: 4,096 balanced tokens 0.9394 | 0.9511; real prefill
    # M 512 0.9859 | 0.9866, M 576 0.9796 | 0.9754, M 1024 0.9656 | 0.9680, M 1536 0.9634 | not counted, M 3072 0.9696 |
    # 0.9742; M 1024 uniform 0.9823 | 0.9788, balanced 0.9703 | 0.9725; decode M 256 0.9738 | 0.9759, M 64 0.9957 |
    # 0.9925.  The cuts ON TOP of that, (q15 + cut) / q15 (the range over the runs): pass_cut M 48 real decode 0.969 -
    # 0.984 | 0.980, M 64 0.972 - 0.973 | 0.972, the ten other direct-plan points 0.998 - 1.002 | 1.000 - 1.001
    # (resolution of the runs 0.17 - 0.55 % | 0.11 %); lock_on M 1024 real prefill 0.925 - 0.938 | 0.945 - 0.959, the
    # seven other points of the 64-row build 0.990 - 1.002 | 0.992 - 1.002 (resolution 0.41 - 0.82 % | 0.21 %; one more
    # run on B had a bad hold of the q15 arm).  As first built both cost 0.0 - 0.5 % at those other points.  pass_cut: 20
    # integer divisions that every call carried (16 of them per token row of every reducer), now behind the cut's own
    # branch.  Of lock_on's cost, 0.7 us were host checks and 1.0 us the rule in every plan launch.  The work buffers behind the slab
    # plane of a lock_on build keep their place in the arena modulo 1 GiB (LOCK_PLACE; with alloc= the 64-row fast
    # build asks for 1,026 MiB more arena than q15 for that; without alloc= nothing places the buffers).  Against the
    # baseline at its best configuration, q15 alone moved 4,096 balanced tokens from 0.824 | 0.823 to 0.774 | 0.783 and
    # M 1024 real prefill from 1.029 | 0.997 to 0.994 | 0.965 in those runs (the level at M 1024 real moves with the
    # draws; the table of record is in docs/06-experiments.md).
    fast: bool = False
    # The rows of a HOT expert laid evenly over its tiles (kernel/cut.py hot_even; docs/02-the-idea.md).
    # DEFAULT since zmoe-r14: None = on where the build can take it (`HOT` and kernel/cut.py hot_ok of the default
    # cost model: the one-launch plan of a 32-row build, and of a 64-row build whose tiles have 24 units or more,
    # I >= 1536), else False.  hot_even=False (TAG_VALUES): off, the kernel of zmoe-r13c byte for byte ("the base"
    # below).  The sorter lays an expert's rows as full tiles and a rest (64 + 2 rows: four real 16-row blocks and
    # one).  The tiles of one expert are neighbors on the line, so in a call that takes the aligned grid they are the
    # pieces of neighboring ranks of ONE XCD (xcd_rank) and start the same weight stream together; but the short tile
    # sweeps its K steps faster and runs away, and the second reader finds none of the first one's lines in the XCD's
    # cache: the expert's weights cross from memory once per tile (measured, M 576 real prefill: gate / up of a
    # one-block tile ends at 498 us, of a four-block tile at 650 us; read / needed 1.038, cache hit rate 8.3 %).
    # With hot_even the one-launch plan lays row r of an expert with k >= 2 tiles as row r // k of its tile r % k: k
    # tiles of the same real blocks, which sweep in step, so the followers read the leader's lines from the cache.
    # ONLY in a call whose compute launch takes the aligned grid (g = None, no more tiles than workgroups, the rule
    # pays: `HOT`, kernel/cut.py hot_aligned): the tiles, the line, the ranks and every piece are those of the base,
    # so are the partials (a row's arithmetic does not depend on its place in a tile) and the order of the reducers'
    # sums (slot order): THE BITS OF y ARE THE BASE'S IN EVERY CALL.  Any other call (a grid given by the caller, more
    # tiles than workgroups, the lock rule's line) keeps the sorter's layout and the base's plan, word for word.
    # Builds: the one-launch plan (plan_one), tiles of 2 .. 8 blocks whose cost is near-equal whatever their blocks are
    # (kernel/cut.py hot_ok: the 32- and 64-row builds of the default model), no chain_on / fit_on / bal_on; every
    # other build is the build without the field.  The compute kernel is not touched: instruction for instruction the
    # base's.  A plan made again by the sorter's kernels (after a flag-wait deadline of the one-launch plan) has the
    # sorter's layout: slower, same bits.
    # MEASURED.  Bytes read from memory per call, counted (system B, one input): M 576 real prefill 5,278 -> 4,822 MB
    # (read / needed 1.038 -> 0.948, cache hit rate 8.3 -> 16.2 %), M 768 5,976 -> 5,292 MB (1.041 -> 0.922): two tiles
    # in step on one XCD keep 91 - 93 % of the second stream out of memory.  Held, by mean, A | B, flag / no flag:
    # M 576 0.960 | 0.963, M 640 0.955 | 0.952, M 768 0.958 | 0.937, M 896 0.965 | 0.951, M 512 (32 rows) 0.940 |
    # 0.933, M 1024 real 0.954 | 0.974 (its draws of no more than 256 tiles); uniform and balanced routing 0.997 -
    # 1.004 | 0.998 - 1.001 (A/A 0.998 - 1.005 | 1.000); on top of fast=True the same (M 576 0.965 | 0.964).  Bits: the
    # 94 reference calls give the bits of the build without the flag.  Not a field of the preset `fast`: the default
    # has it.  The correctness matrix (a grid in every row) never takes this path: what holds a laid call to the
    # reference is rows at the rule's grid (194 laid rows of 1,511 checked).
    hot_even: bool | None = None
    # Channel exponents for the q15 slab; OFF by default; IN THE PRESET `fast` since zmoe-r14b, wherever the preset has
    # slab_q15; a field of q15 builds with MXFP4 weights only (CS below: in every other build the kernel is the one
    # without the field, byte for byte).
    # WHY: the 8 values of a q15 slot share one exponent, so the 7 slot neighbors of an output channel that is 2^k
    # larger lose k bits (from 16 x on, elements leave the tolerance; the last layer of DeepSeek-V3 has such
    # channels).  The design ASSUMES that the size of a partial output in channel c of expert e follows the norm of
    # row c of that expert's down projection, so the cure is static: one exponent s[e, c] >= 0 per (expert, channel),
    # made from the packed weights (cs_exponents: a row more than 8 x above the smallest level of its slot is scaled
    # down into 4 - 8 x of it; 8 x is what plain q15 carries without an element more outside).
    # WHERE: (1) FOLDED into the down projection: where an exponent is not zero the op keeps a copy of the E8M0 scales
    # of W2 with s subtracted from every scale byte of row (e, c) (an MXFP4 scale block is 32 weights of ONE row:
    # exact), so the sweeps make 2^-s x the partial and the packer stores it with the instructions of plain q15.
    # (2) undone by the REDUCERS in two parts, s = sl[c] + own[e, c]: the LAYER's exponent sl[c] (the largest over the
    # experts) once per output value, and an expert's OWN remainder per route.  A word of the tables' header says
    # which the weights need, and a reducer runs ONE of three copies of its whole share (make_tail: picked once,
    # behind its flag wait): (1) exponents of zero throughout (weights of one scale: every test and timing point; the
    # 15 layers of DeepSeek-V3 sampled below its last have slots within 4.45 x): plain q15's reducer, instruction for
    # instruction, and the kernel reads the caller's scales: nothing is paid but the header's load; (2) the layer has
    # exponents: + two loads and two vector multiplies per 256 slots (small shares: one load per segment, in front of
    # its slab loads); (3) a row that is not zero has an exponent of its own: + two loads and four packed multiplies
    # per slot and route.  slab_cs = 2 / 3 (measurements) takes the second / third copy whatever the exponents are
    # (the same kernel: the header is data).  Powers of two: every step is exact, so exponents of zero give the bits
    # of plain q15 (reference 0ec1c62d4e4e495a) in all three; an exponent goes up to CS_SMAX = 30 and a slot without a
    # writer stays 0 under every factor (_widen2).
    # WHAT THE FLAG HOLDS IS WHAT WAS MEASURED, no more (three ops on one set of packed tensors, synthetic weights and
    # inputs, DeepSeek-V3 and its TP8 shard, systems A and B; per call the rule of the correctness matrix: PASS /
    # PASS(ties) / FAIL; the default op, fp32 partials, fails it in none of the calls below):
    #   weights of one scale                    the bits of plain q15 (33 of 33 calls; the 94 reference calls; the
    #                                           correctness matrix: 350 rows, 0 FAIL)
    #   the row norms of DeepSeek-V3 layer 60   the rule passes in 86 of 89 calls (33 of 33 in a first set of runs, 53
    #   given to those weights                  of 56 in a second); 39 of 42 under an expert mask; the 3 that fail have
    #                                           1 - 3 elements outside that the default does not have (err / tol 1.09 -
    #                                           1.37).  Through ZMoeOp(fast=True), other draws: 29 of 33 (11 of 15
    #                                           under a mask; 1 - 2 elements, err / tol 1.06 - 1.22): together 115 of
    #                                           122 (a later set of calls: 369 of 370).  The pattern of the one real
    #                                           layer sampled: 13 - 14 channels with a layer exponent, the largest 2,
    #                                           no expert with factors of its own
    #   ONE channel scaled, in every expert or  2 FAIL in 64 calls, each by one element of the large channel itself
    #   every second (2^6 .. 2^33; zero rows,   (a value near zero in a channel far above the output's rms); a second
    #   zero experts, both ends of the range)   set of runs 3 in 73; through ZMoeOp(fast=True) (2^3 .. 2^10) 8 in 78
    #                                           (DeepSeek-V3 3 in 60, its TP8 shard 5 in 18), by 1 - 5 elements
    #   every expert its OWN channel scales     the flag removes 99.7 % of the elements plain q15 puts outside the
    #   (8 - 64 channels x 2^2 .. 2^12)         tolerance; 1 - 54 per call REMAIN and the rule FAILS in 36 of 55 calls
    #   a channel that is large by ALIGNMENT    NOT SEEN: the exponent is made from the row norms of W2 alone.  Equal
    #   of its row with the activations         norms, a column 23 - 62 x the output's rms (constructed): every exponent
    #                                           0, the bits of plain q15 in 12 of 12 calls, the rule fails in 5
    #   real weights with real inputs           NOT RUN (the sample of the real model holds row norms, no activations)
    # So: not "the tolerance for any weights", and not the default's on a layer with the layer-60 pattern.  It
    # removes the loss of plain q15 on the pattern measured in the one real layer (to 1 - 3 elements of a call in 3 of
    # 89 calls); weights whose experts have unrelated channel scales, or activations that single out a channel, can
    # leave elements outside the tolerance that the default (fp32 partials) does not have.
    # THE CALLER'S TENSORS: nothing of them is written.  The exponents and the fold are made from the packed (w2, s2)
    # the op was given, once per VERSION of those tensors: every launch compares their version counters (ZMoe.compute,
    # _cs_sync: two attribute reads) and an in-place torch operation on them, or on a view of them, makes the tables
    # and the fold again in front of the next launch (before this was built, the output was wrong after such a
    # write).  A write that torch does not count (through `.data`, numpy / DLPack / another library's handle on the
    # memory, a device kernel; tensors made in inference mode have no counter) is NOT seen: ZMoeOp.cs_remake().
    # COST, (q15 + flag) / q15, held, by mean, A | B, at 4,096 balanced tokens, M 256 decode, M 1024 / 1536 real
    # prefill, M 1024 uniform: copy 1: 0.9976-1.0035 | 0.9983-1.0021, each inside its run's resolution; copy 2 forced:
    # 0.9949-1.0060 | 0.9947-1.0011; copy 3 forced: 1.0043-1.0317 | 1.0039-1.0355 (over 1 % at 4,096 balanced tokens
    # and M 1024 uniform: 16 loads more per iteration next to 8).  AT M 19 - 48 DECODE (shares that cross a token row
    # or are of 128 quads or fewer: the reducers' path of small shares; six points, held, by mean, A | B): copy 1:
    # 0.9996-1.0029 | 1.0010-1.0020 (a second set of runs: 1.0011-1.0022 | 1.0006-1.0018): inside its run's resolution
    # or up to 0.09 % beyond it; it was 1.006-1.018 while the three were loops inside one copy of the share.  Copy 2
    # forced: 1.0064-1.0191 | 1.0070-1.0188; copy 3 forced: 1.0111-1.0228 | 1.0105-1.0224: NOT closed.  A reducer that
    # reads the tables behind its flag wait ends later, whichever of its two paths reads them and however few lanes do
    # (three variants of the layer's copy, each at the layer's cost); from M 256 on the same loads hide under the
    # reducer's slab loads.
    # NEXT TO pass_cut (the 16-row build of `fast`): copy 1 is NOT free there: (q15 + pass_cut + flag) / (q15 +
    # pass_cut) on weights of one scale 1.0095, 1.0092, 1.0078, 1.0017 at M 27, 28, 36, 64 decode (system A, held, by
    # mean; resolution 0.08 %), the time of the layer's copy forced in the same build to 0.03 % (the same run, without
    # the cut: flag / q15 1.0003, 1.0006, 1.0007, 1.0013).  ZMoeOp(fast=True) therefore runs the builds without the
    # field on weights whose header's word is 0 (kernel/op.py _cs_word).
    # THE CAUSE (measured in this build, it is also what the layer's copy pays): the path of small shares (red_sum,
    # slab_quad) issues a route's 16 B slab load and widens it before the next route's load exists; where the compiler
    # keeps that order the kernel waits behind every one of the K loads (8 latencies in series: about 3.5 us of a
    # 380 us call), where it moves the loads together it waits once.  Listing (compile only): the reducers of the
    # 16-row builds of q15 and of q15 + pass_cut have 6 runs of 8 such loads issued together, q15 + flag 18 (three
    # copies), q15 + pass_cut + flag 16 and 16 single loads more.  Not at M 32 (256 / M whole: no share crosses a row).
    # A CURE, measured, NOT in this tree (every load of the K quads first, then the widening; same arithmetic), over
    # the build without the field, M 27, 33, 36, 64 decode, system B, held, by mean (resolution 0.11 %): the plain copy
    # 1.0007, 1.0003, 1.0001, 1.0012 (as built: 1.0109, 1.0076, 1.0078, 1.0017); the layer's copy forced 1.0015,
    # 1.0013, 1.0012, 1.0021 (as built: 1.0111, 1.0080, 1.0081, 1.0016); the per-route copy forced 1.0062, 1.0070,
    # 1.0075, 1.0036.  It changes the builds with the field, so all their checks would have to run again.
    # The tables' address rides in the debug buffer's argument: not in a ktime / dump_h build.
    # bf16-weight builds: NOT BUILT, the field changes nothing there (the table is made from packed MXFP4 weights; as
    # with `fast`, no such build is timed): a q15 slab on bf16 weights keeps the limit above.
    slab_cs: bool = False

    def __new__(cls, *args, **kw):
        # The fields the caller named, for `fast`: a preset never replaces a named field.  (dataclasses.replace names
        # every field: a resolved configuration is copied as it is.)
        self = object.__new__(cls)
        object.__setattr__(self, "_named", frozenset(kw) | frozenset(tuple(cls.__dataclass_fields__)[: len(args)]))
        return self

    def _fast_fields(self):
        """`fast`: the fields the preset switches on in THIS build, from its structure (weight type, tile height, plan);
        never a field the caller named, never one the build cannot take (the assertions of __post_init__)."""
        if not (self.fast and self.w_dtype == "fp4" and self.BM in (16, 32, 64, 128, 256) and self.H % 64 == 0 and self.NFC >= 2 and not self.dump_h):
            return ()
        on = []
        named = self.__dict__.get("_named", ())
        if not (self.slab_f16 or self.slab_bf16 or self.frontier) and all(self.nbd(n) % 2 == 0 for n in range(1, self.nm + 1)):
            on.append("slab_q15")
            # slab_cs, the channel exponents of the q15 slab (in the preset since zmoe-r14b),
            # goes with the format it belongs to: on wherever the preset switches slab_q15 on, and where the caller named
            # slab_q15=True next to the flag; NOT where the caller named the format off (fast=True, slab_q15=False: fp32
            # partials and the cuts, as before), and not in a ktime build (the tables' address rides in the debug
            # buffer's argument: a stamp build of the fast variant is q15 without the exponents).
            if not self.ktime and (self.slab_q15 or "slab_q15" not in named):
                on.append("slab_cs")
        if self.BM == 16 and self.direct:  # the 16-row build, whose calls plan by themselves: the pass-aligned cut of the direct plan
            on.append("pass_cut")
        if self.BM == 64 and self.E <= 256 and not (self.chain_on or self.fit_on or self.bal_on):  # the 64-row build: lock-step row pieces
            on.append("lock_on")
        return tuple(f for f in on if f not in named)

    def __post_init__(self):
        for f in self._fast_fields():  # `fast`: first, so that every reader below sees the build's fields
            object.__setattr__(self, f, True)
        # A default-on member left at None is switched on here, so that every later reader sees a value.  The old
        # values passed explicitly (TAG_VALUES) rebuild the kernel of zmoe-final byte for byte.
        if self.shadow is None:
            object.__setattr__(self, "shadow", SHADOW_S1)
        if self.slab_blk is None:  # (a row of whole 128 B records; else the row-major slab of zmoe-final)
            object.__setattr__(self, "slab_blk", (self.H * (2 if self.slab_half else 4)) % 128 == 0)
        if self.plan_one is None:
            object.__setattr__(self, "plan_one", True)
        if not self.backoff_ms >= 0:  # (time.sleep would raise inside finish(), after the status word was cleared)
            raise ValueError(f"backoff_ms = {self.backoff_ms}: the bound of the wait before a deadline relaunch must be >= 0 (ms)")
        assert self.w_dtype in ("bf16", "fp4"), self.w_dtype
        assert all(f in ("sl", "sl32", "sl64", "pr", "hk") for f in self.SBF) and sum(f in self.SBF for f in ("sl", "sl32", "sl64")) <= 1, f"slab_blk = {self.slab_blk}"
        assert not self.slab_rq or (self.H * (2 if self.slab_half else 4)) % (self.slab_rq * 16) == 0, f"H = {self.H}: a slab row must hold whole records of {self.slab_rq * 16} B"
        assert "pr" not in self.SBF or "sl32" in self.SBF, "slab_blk 'pr' pairs the stores of 128 B row records ('sl32')"
        assert "hk" not in self.SBF or 0x70000000 // (self.I * 2) * 64 >= self.h_bytes, f"I = {self.I}: the padding row of the K32-major h scratch must lie behind the scratch"
        if self.SEAM is None:
            object.__setattr__(self, "SEAM", max(24, 24 * 2048 // self.I))
        bms = (16, 32, 64, 128, 256) if self.fp4 else (16, 32, 64)
        assert self.BM in bms, f"BM = {self.BM}: rows per tile must be one of {bms} for {self.w_dtype} weights"
        assert self.H % 64 == 0, f"H = {self.H}: must be a multiple of 64 (16-column blocks x 4 wavefronts)"
        assert self.I % C == 0, f"I = {self.I}: must be a multiple of {C} (neurons per unit)"
        assert self.H % self.KS == 0 and self.I % self.KS == 0, f"H = {self.H}, I = {self.I}: {self.w_dtype} weights need multiples of {self.KS}"
        assert self.act in ("silu", "mul"), self.act
        assert not (self.ktime and self.dump_h), "one debug buffer: ktime and dump_h are separate builds"
        assert not self.kpass or (self.ktime and not self.chain_on and all(self.ncp(n) <= 15 for n in range(1, self.nm + 1))), "kpass: a ktime build, no chain seams, at most 15 down passes"
        if self.frontier is None:  # default-on where the configuration can take it (the two assertions below)
            object.__setattr__(self, "frontier", not (self.chain_on or self.fit_on or self.slab_half or self.bal_fb or self.dump_h)
                               and 1 <= self.K <= 128 and self.lds_bytes >= FR_CACHE + self.NRB * self.K * FR_ENT)
        assert not self.frontier or not (self.chain_on or self.fit_on or self.slab_half or self.bal_fb or self.dump_h), "frontier: not with chain seams, fit_on, a half-precision slab, bal_fb or dump_h"
        assert not self.frontier or (self.K <= 128 and self.lds_bytes >= FR_CACHE + self.NRB * self.K * FR_ENT), "frontier: the route cache of a block of rows lies in LDS"
        if self.nla is None:  # default-on where the configuration can take it: the build has the gated chain
            object.__setattr__(self, "nla", "gate1")  # (make_phases: NLG, the (8, 4, 2, 1) passes) and neither K split
            if self.ksplit_on or self.kbytes or not self.nla_la(1, 1, True) or self.g_slots(1) != (8, 4, 2, 1):
                object.__setattr__(self, "nla", False)
        # g1x and dp1 are default-on (since zmoe-r13b) where the configuration can take them = the build has the
        # gated chain (NLG; resolved behind nla).  False for both is the kernel of zmoe-r13.
        if self.g1x is None:
            object.__setattr__(self, "g1x", False)  # (NLG reads nla_la, which reads g1x: a value first)
            object.__setattr__(self, "g1x", bool(self.NLG))
        if self.dp1 is None:
            object.__setattr__(self, "dp1", bool(self.NLG and self.pack and not self.chain_on))
        # dpu is default-on (since zmoe-r13c) where the build can take the chain (DPU: resolved behind nla and g1x,
        # which NLG reads).  dpu=0 is the kernel of zmoe-r13b.
        if self.dpu is None:
            object.__setattr__(self, "dpu", 4)  # (DPU reads dpu: a value first)
            object.__setattr__(self, "dpu", 4 if self.DPU else 0)
        assert self.dpu in (0, 4, 8) and not isinstance(self.dpu, bool), f"dpu = {self.dpu}: 0 (off), 4 or 8 (units of the largest piece that takes the chain; None: 4 where the build has the chain)"
        # hot_even is default-on (since zmoe-r14) where the build can take it: HOT (the one-launch plan, resolved
        # above; tiles of 2 .. 8 blocks; no other plan tail) and kernel/cut.py hot_ok of the default cost model
        # (tiles of near-equal cost whatever their blocks: the 32- and 64-row builds).  Elsewhere False: the field then
        # says what the build is.  hot_even=False is the kernel of zmoe-r13c.
        if self.hot_even is None:
            object.__setattr__(self, "hot_even", True)  # (HOT reads hot_even: a value first)
            object.__setattr__(self, "hot_even", bool(self.HOT and ZC.hot_ok(self.nm, self.U, ZC.model(self.H, self.bpe, self.nm))))
        assert self.hot_even in (False, True), f"hot_even = {self.hot_even}: True, False, or None (on where the build can take it)"
        assert not self.dp1 or self.NLG, "dp1 needs the gated chain (nla='gate1' in an MXFP4 build of tile height 16 or 32, no K-split lever): its form for a build without that chain is not built"
        assert not self.chain_on or self.U < 256, "chain seams: an owner polls the ranks of its tile with a lane each"
        assert not (self.fit_on and self.chain_on), "fit_on and chain_on are exclusive for now: the fit plan tail (sub-tiles) makes no chain cuts"
        assert not self.bal_on or (self.chain_on and self.XCDS == 8), "bal_on needs chain_on (and the 8 XCDs its closed form is written for)"
        assert not self.bal_col or self.bal_on, "bal_col is a variant of bal_on"
        assert not self.stall or (len(self.stall) in (3, 4) and self.stall[0] >= 1 and (len(self.stall) == 3 or self.stall[3] >= 1)), "stall = (m, r, us[, d])"
        assert not self.wskew or (len(self.wskew) == 3 and 0 <= self.wskew[0] < 16), "wskew = (wavefront mask, us, sites)"
        assert self.pad == 0 or (self.fp4 and 0 < self.pad <= 4096), "pad: a debug build of the MXFP4 sweeps"
        assert set(self.shadow) <= {"st", "rd", "re", "sc", "u2", "bw", "sp", "fl", "lw"}, f"shadow = {self.shadow}: unknown feature"
        assert not (set(self.shadow) & {"bw", "sp", "fl", "lw"}) or "u2" in self.shadow, "shadow: bw, sp, fl, lw are variants of u2"
        assert "u2" not in self.shadow or {"st", "rd", "sc"} <= set(self.shadow), "shadow: u2 needs st, rd, sc"
        assert 1 <= self.share_n <= self.CUS // self.XCDS // 2, f"share_n = {self.share_n}: 1 .. {self.CUS // self.XCDS // 2}"
        assert self.share_n == 1 or not self.chain_on, "share_n > 1 and chain_on: a chain owner waits while it holds a CU"
        assert self.NFC >= 2, f"BM = {self.BM}: the chunk buffers leave no room for the weight ring in {LDS_LIMIT} B of LDS"
        assert self.w1_bytes < 2**31 and self.w2_bytes < 2**31, "per-expert weights must be < 2 GiB"
        assert 1 <= self.K < 128, f"K = {self.K}: route slot is 7 bits of sorted_ids"
        assert self.slab_f16 + self.slab_bf16 + self.slab_q15 <= 1, "slab_f16, slab_bf16 and slab_q15 are formats of the same slab: pick one"
        assert not self.lock_on or not (self.chain_on or self.fit_on or self.bal_on), "lock_on: not with chain_on, fit_on or bal_on (their plan tails make other tables)"
        assert not self.lock_on or (self.E <= 256 and self.BM <= 256), "lock_on: the lock sorter has a lane per expert and per row of a tile"
        if self.slab_half:
            assert not self.dump_h and all(self.nbd(n) % 2 == 0 for n in range(1, self.nm + 1)), (
                f"H = {self.H}, BM = {self.BM}: the pair-packed slab needs an even number of 16-column blocks per wavefront and D pass")
        assert self.slab_cs in (False, True, 2, 3), f"slab_cs = {self.slab_cs}: False, True, or 2 / 3 (measurements: the reducers' layer path / per-route path whatever the exponents are)"
        assert not self.CS or not (self.ktime or self.dump_h), "slab_cs: the tables' address rides in the debug buffer's argument: not in a ktime or dump_h build"
        object.__setattr__(self, "_direct", (self.direct1, self.direct2))  # the host path asks per call (1.7 us through the properties)

    PBITS = property(lambda s: (s.H // 64).bit_length())  # frontier: bits of a progress word's count (64-column groups, 0 .. H / 64)
    NRB = property(lambda s: max(1, min(32, 256 // s.K)))  # frontier: token rows of a reducer's block (a lane per route in the poll)
    EMAX = property(lambda s: (1 << (31 - s.PBITS)) - 1 if s.frontier else 2**31 - 1)  # the op's epoch wraps here (frontier: it shares a dword with the count)
    # reducers at most: one per CU; share_n = N > 1: XCDS (CUS / XCDS / N - 1), e.g. 120 for two launches, 56 for four
    rcap = property(lambda s: s.CUS if s.share_n == 1 else s.XCDS * (s.CUS // s.XCDS // s.share_n - 1))
    nm = property(lambda s: s.BM // 16)
    U = property(lambda s: s.I // C)  # units per tile
    fp4 = property(lambda s: s.w_dtype == "fp4")
    LOCK = property(lambda s: s.lock_on and s.nm >= 2)  # row pieces need tiles of at least two 16-row blocks
    HOT = property(lambda s: s.hot_even and 2 <= s.nm <= 8 and s.P1 and not (s.chain_on or s.fit_on or s.bal_on))  # hot_even: a build that can take it (and kernel/cut.py hot_ok of its cost model)
    bpe = property(lambda s: 0.53125 if s.fp4 else 2.0)  # bytes per weight element (MXFP4: a nibble and 1 / 32 of a scale byte)
    KS = property(lambda s: 128 if s.fp4 else 32)  # K per 16 B weight load = SUB MFMA K32 sub-steps
    SUB = property(lambda s: s.KS // 32)
    GSP = property(lambda s: 128 // s.KS)  # K steps per operand chunk (128 of K, staged in LDS)
    XB = property(lambda s: s.nm * 4096)  # one operand chunk in LDS: BM rows x 128 of K, bf16
    LA = 2  # weight lookahead, K steps (= ring slots); measured: 1 is 9 % slower, 3 the same
    # MFMA accumulators (16 rows x 16 columns, fp32) a wavefront carries through a hot loop, in AGPRs.  bf16
    # weights keep every fragment of a K step in registers (no upconvert), so fewer fit without spills.
    NACC = property(lambda s: 64 if s.fp4 else 48)
    SLOT = property(lambda s: s._slot(s.NFC))  # ring slot: NFC KiB of weights, then 256 B per scale group
    # fragments per ring slot: what fits the LDS next to the chunk buffers (4 wavefronts x LA slots)
    NFC = property(lambda s: max([n for n in range(2, 17, 2) if LAX * s.XB + s.LA * 4 * s._slot(n) <= LDS_LIMIT], default=0))

    def lay(self, nme):
        """LDS layout of the sweeps of a tile with nme real 16-row blocks -> (bytes of an operand chunk buffer,
        fragments per ring slot).  Without `fit`: the build's (XB, NFC) for every tile.  With it a build has TWO
        layouts: its own for the tiles of more than half its height, and for the shorter ones that of the smallest
        build height >= 32 and >= half the build's that holds the tile (BM 64 build: tiles of up to 32 rows as the BM 32
        build sweeps them, 16 fragments per slot; BM 128 build: tiles of up to 64 rows as the BM 64 build, 14
        fragments; its own tiles have 10).  Two, not one per height: every layout adds per-lane constants that stay
        in registers through the whole work loop, and with three the BM 128 build spills."""
        if not self.fit:  # (also the BM 16 build of an op with fit_on: one height, the plain build)
            return self.XB, self.NFC
        n2 = max(2, self.nm // 2, 1 << (nme - 1).bit_length())
        return n2 * 4096, max(n for n in range(2, 17, 2) if LAX * n2 * 4096 + self.LA * 4 * self._slot(n) <= LDS_LIMIT)

    def nla_la(self, n, nme, gate=False):
        """cfg.nla: K steps of look-ahead (= ring slots = chunk buffers) of the plain gate / up remainder sweep of n units
        of a tile with nme real 16-row blocks; 0: the build's (LA, LAX).  The deepest ring up to the wanted depth that
        fits the build's LDS with slots of the sweep's 2 n fragments and keeps every wait count inside vmcnt's 6 bits.
        nla="gate1": 0 for the sweeps of the default chain; `gate`: the one-unit sweep of the gated chain."""
        if self.nla == "gate1" and not (gate and n == 1):
            return 0
        if not self.nla or not self.fp4 or nme != 1 or n not in (1, 2, 4) or n not in self.g_slots(nme)[1:]:
            return 0
        want = dict(zip((1, 2, 4), self.nla if isinstance(self.nla, tuple) else (6, 4, 3)))[n]
        if self.g1x and gate and n == 1 and self.nla == "gate1":  # g1x: the ring of the 4-step loop (its rotation: the identity)
            want = 4
        xb = self.lay(nme)[0]
        fit = [d for d in range(3, want + 1) if d * (xb + 4 * self._slot(2 * n)) <= self.lds_bytes and (d - 1) * (2 * n + 2) + n <= 63]
        return fit[-1] if fit else 0

    def _slot(self, nf):
        return nf * 1024 + (-(-nf // 8) * 1024 if self.fp4 else 0)

    LCTL = 0  # the poll word of the flag wait (in the first chunk buffer: no sweep is running then)
    lds_bytes = property(lambda s: max([LAX * s.XB + s.LA * 4 * s.SLOT] + [LAX * xb + s.LA * 4 * s._slot(nf) for xb, nf in (s.lay(n) for n in range(1, s.nm + 1))]))
    h_bytes = property(lambda s: s.BM * s.I * 2)  # h scratch of one workgroup
    w1_bytes = property(lambda s: 2 * s.I * s.H // 2 if s.fp4 else 2 * s.I * s.H * 2)  # per expert
    w2_bytes = property(lambda s: s.H * s.I // 2 if s.fp4 else s.H * s.I * 2)
    SCK1 = property(lambda s: (s.H + 255) // 256)  # E8M0 scale layout: 256 B per (32 rows, 256 K)
    SCK2 = property(lambda s: (s.I + 255) // 256)
    s1_bytes = property(lambda s: (2 * s.I // 32) * s.SCK1 * 256)  # per expert
    s2_bytes = property(lambda s: (s.H // 32) * s.SCK2 * 256)
    slab_half = property(lambda s: "f16" if s.slab_f16 else "bf16" if s.slab_bf16 else "q15" if s.slab_q15 else None)  # None: fp32 partials
    CS = property(lambda s: bool(s.slab_cs and s.slab_q15 and s.fp4))  # slab_cs: channel scales: in a q15 build with MXFP4 weights only (True, 2, 3: the same kernel)
    cs_bytes = property(lambda s: CS_HDR + 4 * s.H + 4 * s.E * s.H)  # ... its tables (cs_tables): header, the layer's factors, the experts' own
    slab_bytes = property(lambda s: s.BM * s.H * (2 if s.slab_half else 4))
    SBF = property(lambda s: ("sl32", "pr") if s.slab_blk is True else tuple(s.slab_blk or ()))  # features of slab_blk
    # block-contiguous slab: 16 B units (fp32: a quad of columns; half-precision: a slot) per row record; 0: row-major
    slab_rq = property(lambda s: 4 if "sl" in s.SBF else 8 if "sl32" in s.SBF else 16 if "sl64" in s.SBF else 0)
    ZR = property(lambda s: (s.chain_on or s.slab_half is not None or (s.fp4 and s.BM == 64 and "pr" in s.SBF)) if s.zreg is None else bool(s.zreg))
    # the duplicate check is in force: not in a bal_on build, whose plan kernel is another one (a bal_on build keeps
    # the precondition: the K expert ids of a token must be distinct)
    DUP = property(lambda s: s.dup_check and not s.bal_on)
    GAP = property(lambda s: (s.ksplit_on or s.chain_on or s.slab_half is not None or s.fit_on or s.pass_cut or bool(s.zreg) or s.KB) if s.arg_gap is None else bool(s.arg_gap))
    # the one-launch plan is built (plan_one, and a build it applies to: see the field).
    # plan_one AND lock_on: ONE launch with the lock rule inside (zmoe_plan1 of a LOCK build runs compile_lock_sort's
    # rule from the counts it has behind its flag wait and lays the lock line: same buffers as the lock sorter + lock
    # tail, word for word; a BM 16 build has no row pieces: plan_one alone).  The calls the one-launch plan does not
    # take (its limits, a plan made again after a deadline, the rule switched off on the host: ZMoe.lock_rule,
    # lock_fits) are planned by the lock path's kernels.
    P1 = property(lambda s: s.plan_one and s.DUP and s.share_n == 1 and s.E <= min(s.CUS, 256))
    # Direct plan (decode): the compute kernel plans by itself from the top-k ids: no sorter launch, no plan launch.
    #   route plan (mode 1): a lane per route (M K <= 256), every active expert one tile (M <= BM), tables in LDS;
    #   token plan (mode 2): a lane per token and per expert (M <= 256, E <= 256, K <= 8), any number of tiles per
    #                        expert; one KiB of global memory per workgroup.  Tiles of up to 64 rows: decode
    #                        sizes never use taller ones, and the plan code costs the BM 128 build 7 VGPR spills.
    direct1 = property(lambda s: s.lds_bytes + PLAN_BYTES <= LDS_LIMIT and not s.dump_h and s.E <= 1024)
    direct2 = property(lambda s: not s.dump_h and s.E <= DMAX and s.K <= 8 and s.lds_bytes >= SC_END and s.nm <= 4)
    direct = property(lambda s: s.direct1 or s.direct2)

    # the "dp" D sweep (one-unit pieces of one-row tiles, MXFP4) needs PACK_BYTES of LDS behind the ring
    pack = property(lambda s: s.fp4 and not s.dump_h and s.lds_bytes + (PLAN_BYTES if s.direct1 else 0) + PACK_BYTES <= LDS_LIMIT)

    # K split of a ONE-UNIT gate / up pass over the four wavefronts (MXFP4, tiles with one real row block):
    # wavefront v sweeps the quarter v of K for all 64 neurons (8 fragments, H / 512 K steps) instead of all of K for
    # its own 16 neurons (2 fragments, H / 128 steps); the four partial sums meet in LDS before the activation.  A
    # narrow K step is bound by its fixed part (measured 0.38 us + 0.07 us per fragment), not by its bytes.  Needs
    # the free half of a 16-fragment ring slot (private operand buffers, exchange cells) and whole 128-wide K steps.
    # Used by calls with no more units than CUs (every piece of the rule's grid is then one unit: M = 1).
    # OFF by default (ZMoeConfig.ksplit_on): the four partial sums of a neuron's gate . x and up . x are added BEFORE the
    # activation, inside the neuron's chain (one workgroup, one pass); whether that is still "each neuron a complete
    # chain" depends on how the rule is read.  It also changes the last bits of h for the calls that take it.
    # Measured at M 1 on the first system: the gate / up pass 29.2 -> 20.4-21.4 us.
    ksplit = property(lambda s: s.ksplit_on and s.fp4 and s.NFC >= 16 and s.H % 512 == 0 and s.H >= 1024)
    # cfg.kbytes applies to this build (the same conditions; H a multiple of 512 also gives whole K steps per half)
    KB = property(lambda s: bool(s.kbytes) and s.fp4 and s.NFC >= 16 and s.H % 512 == 0 and s.H >= 1024)
    # kbytes="gate" in a build whose one-row-block phase has the K-split passes: the split is decided per call (`kb_gate`)
    KBG = property(lambda s: s.KB and s.kbytes in ("gate", "gate1") and s.g_slots(1) == (8, 4, 2, 1))
    KBN = property(lambda s: 1 if s.kbytes == "gate1" else 2)  # units a rank may hold for the gate to take the split
    # cfg.dpu in a build that has its chain (the field): units of the largest piece that takes it; 0: the flag changes nothing
    DPU = property(lambda s: s.dpu if (s.dpu and s.fp4 and s.BM == 16 and s.NLG and s.direct and not s.chain_on and not s.fit_on and not s.dump_h
                                       and s.g_slots(1) == (8, 4, 2, 1) and s.nbd(1) % 2 == 0 and "fw_post" not in s.xdbg) else 0)
    # nla="gate1" in a build that has the deep one-unit sweep and no K split: the chain is chosen per call (`kb_gate`, n = 1)
    NLG = property(lambda s: s.nla == "gate1" and not s.ksplit and not s.KB and s.nla_la(1, 1, True) > 0)

    # Pass-aligned cut (direct plan, no more tiles than workgroups, the grid rule does not align: 129 .. 153
    # tiles on 256 CUs, decode around M 64 on DeepSeek-V3).  The equal-unit cut w T // ge gives shares of T / ge
    # units (18.25: 18 or 19, at drifting offsets), so nearly every piece ends in a narrow or masked gate / up pass.
    # Here every share is s = pcut ceil(T / (pcut g)) units, pcut = the second pass size (4 units: whole passes of 8
    # and one of 4), on ge = ceil(T / s) workgroups: cut[w] = w s, the writers of a tile by division.  Closed form.
    # Measured -3 to -5 % of the call at M 64 real routing.  OFF by default only because it changes which workgroup
    # writes which partial, hence the last bits of y, for the calls that take it (the default build keeps its bits);
    # it bends no design rule.  Part of the preset `fast`.
    pcut = property(lambda s: (s.g_slots(1)[1] if len(s.g_slots(1)) > 1 else s.g_slots(1)[0]) if s.pass_cut and s.direct else 0)

    # Tile height fitted to the grid, on the device.  The best height is the smallest whose tiles fit a
    # grid of one workgroup per tile (one tile more and every workgroup crosses a tile boundary), and only the
    # routing tells which that is.  With `fit` a build of height BM runs tiles of 16, 32, .. BM rows:
    #   - a tile of up to half the build's height is swept with the LDS layout (ring, passes) of the build of half
    #     that height (`lay`), so a short tile costs in a tall build about what it costs in a short one;
    #   - token plan (M <= 256): every expert in 16-row tiles when those fit the launch grid, else in BM-row tiles:
    #     two tile counts from the experts' row counts in the prefix sum the plan does anyway, one compare;
    #   - sorter plan: the sorter lays BM-row tiles; the plan tail counts the sub-tiles of 16, 32, .. rows they
    #     split into (from the real 16-row blocks of every tile, one prefix sum), takes the smallest height whose
    #     count fits the grid (else BM) and makes the cut table over those sub-tiles; slabs and h scratch slots of
    #     sub-tiles have the stride of their height.
    # No search, no table of shapes, no host input, nothing kept between calls.  OFF by default; not with chain_on.
    fit = property(lambda s: s.fit_on and s.nm >= 2 and not s.dump_h)
    LVT = property(lambda s: s.nm.bit_length() - 1)  # tile heights of a fit build: 16 << level, level 0 .. LVT

    def direct_ok(self, M):
        """The direct plan the kernel can use for M tokens: 0 none (sorter), 1 route plan, 2 token plan."""
        return 1 if self._direct[0] and M <= self.BM and M * self.K <= 256 else 2 if self._direct[1] and M <= DMAX else 0

    def g_slots(self, nme):
        """Units per gate/up pass for a tile with nme real 16-row blocks: full passes of the first size (as many
        as the ring and the accumulators hold), then the binary remainder."""
        top = max(1, min(self.lay(nme)[1] // 2, self.NACC // (2 * nme)))
        top -= top % 2 if top > 1 else 0
        return (top,) + tuple(n for n in (4, 2, 1) if n < top)

    def ncp(self, nme):
        """Column passes of the down projection of a tile with nme real 16-row blocks."""
        return self.H // (64 * self.nbd(nme))

    def nbd(self, nme):
        """16-column blocks a wavefront sweeps per D column pass."""
        return next(n for n in (16, 14, 12, 10, 8, 6, 4, 2, 1) if n <= self.lay(nme)[1] and n * nme <= self.NACC and self.H % (64 * n) == 0)


# --------------------------------------------------------------------------------------------- the schedule
# Closed form, shared by the device code (DSL values) and the host mirror (Python ints).
def xcd_rank(bid, ge, xcds, mn=min):
    """Launch id -> rank, so that the ranks (= consecutive unit ranges) of one XCD are contiguous."""
    x = bid % xcds
    return x * (ge // xcds) + mn(x, ge % xcds) + bid // xcds


def unit_range(w, T_, ge):
    return w * T_ // ge, (w + 1) * T_ // ge


def kb_gate(T_, ge, n=2):
    """ZMoeConfig.kbytes = "gate" (n = 2) / "gate1" (n = 1): the call takes the K-split passes iff its T_ units on ge
    working ranks leave a rank at most n units (the equal-unit cut, the grid rule's slices and the pass-aligned cut
    give every rank at most ceil(T_ / ge)).  Device code (DSL values) and host mirror (Python ints)."""
    return T_ <= (ge + ge if n == 2 else ge)


def writers(tile, U, T_, ge):
    """First and last rank that own a unit of the tile."""
    return ((tile * U + 1) * ge - 1) // T_, ((tile + 1) * U * ge - 1) // T_


def fit_low_model(cfg, model):
    """cfg.fit: the cost model of sub-tiles shorter than the build's height = `model` with the unit cost of the builds
    up to BM 64 (kernel/cut.py model(): the per-unit cost belongs to the layout the tile is swept with)."""
    return model if cfg.nm < 8 else model.but(v=ZC.model(cfg.H, cfg.bpe, 4).v, name=model.name + "/low")


def fit_split(n16, nm, g):
    """Host mirror of the plan tail with ZMoeConfig.fit: real 16-row blocks of the sorter's tiles -> (level,
    real 16-row blocks of the sub-tiles of 16 << level rows): the smallest level whose sub-tiles fit a grid of g,
    else the sorter's tiles."""
    lvt = nm.bit_length() - 1
    lv = next((l for l in range(lvt) if sum((n + (1 << l) - 1) >> l for n in n16) <= g), lvt)
    hb = 1 << lv
    return lv, [min(hb, n - j) for n in n16 for j in range(0, n, hb)]


def fit_tiles(cnt, BM, g):
    """Host mirror of the token plan with ZMoeConfig.fit: rows per expert -> [(expert, rows of the tile)]
    in the kernel's tile order: 16-row tiles when they fit a grid of g, else BM-row tiles."""
    h = 16 if sum((c + 15) // 16 for c in cnt) <= g else BM
    return [(e, min(h, c - r)) for e, c in enumerate(cnt) for r in range(0, c, h)]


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
CS_WIN = 3  # log2 of the window: after the scaling no row of a slot is more than 2^3 = 8 x above the slot's smallest level
CS_SMAX = 30  # the largest exponent
CS_FLOOR = 32  # no folded E8M0 byte goes below it: the bf16 weights the sweeps make (>= 2^-96) and their sums stay normal numbers
CS_HDR = 64  # bytes in front of the tables; dword 0: bit 1 = the layer has exponents, bit 0 = some expert has factors of its own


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


# --------------------------------------------------------------------------------------------- device code
def _bf16x8(v):
    return fx.Vector(v).bitcast(fx.BFloat16)


# ---- half-precision pair-packed slab (ZMoeConfig.slab_q15 / slab_f16 / slab_bf16).  One 16 B slot = 8 values:
#      [0..3] = four columns of the even 16-column block, [4..7] = the same four columns of the odd block of the pair.
#      A slab row is H / 32 pairs of 64 B (= one 64 B line of y each); slot q4 of a pair holds its columns 4 q4 ..+4
#      (even block) and 16 + 4 q4 ..+4 (odd block).
def _f16_bits(f):
    bits = fx.Vector.from_elements([fx.Float32(f).to(fx.Float16)], fx.Float16).bitcast(fx.Int16)[0]
    return fx.Int32(bits) & 0xFFFF


def _pack_half(a0, a1, fmt):
    """Two fp32 quads (even block, odd block) -> 4 dwords of 8 half-precision values (round to nearest even)."""
    a0, a1 = fx.Vector(a0), fx.Vector(a1)
    if fmt == "q15":
        # Block floating point: the 8 values share ONE exponent E (biased, 8 bits: bits 31:30 of the four dwords) and
        # are stored as signed 15-bit integers n, value = n 2^(E - 140): the step is 2^-13 of the power of two at or
        # below the largest magnitude of the slot (so that it is 13.0 .. 14.0 bits; + 512: a largest mantissa that would
        # round to 2^14 takes the next exponent).  The whole fp32 range: E < 13 (magnitudes below 2^-114) stores zeros;
        # an infinity or a NaN among the 8 gives E = 255, which the reducers widen to NaNs (never to a finite number).
        v = [fx.Float32(a[i]) for a in (a0, a1) for i in range(4)]
        m = i32(0)
        for x in v:
            m = fx.max(m, x.bitcast(fx.Int32) & i32(0x7FFFFFFF))
        e = fx.max(i32(13), fx.min(i32(255), (m + i32(512)).shrui(i32(23))))
        sc = ((i32(267) - e) << i32(23)).bitcast(fx.Float32)  # 2^(13 - (E - 127))
        n = [fx.Float32(fx.roundeven(x * sc)).to(fx.Int32) & i32(0x7FFF) for x in v]
        return fx.Vector.from_elements([n[2 * k] | (n[2 * k + 1] << i32(15)) | ((e.shrui(i32(2 * k)) & i32(3)) << i32(30)) for k in range(4)], fx.Int32)
    if fmt == "bf16":
        return fx.Vector.from_elements([pack_bf16x2(a[i], a[i + 1]) for a in (a0, a1) for i in (0, 2)], fx.Int32)
    return fx.Vector.from_elements([_f16_bits(a[i]) | (_f16_bits(a[i + 1]) << i32(16)) for a in (a0, a1) for i in (0, 2)], fx.Int32)


def _q15_scale(d):
    """The four dwords of a q15 slot -> the fp32 factor of its integers, 2^(E - 140) (E = 255: NaN)."""
    e = fx.Int32(d[0]).shrui(i32(30)) | (fx.Int32(d[1]).shrui(i32(30)) << i32(2)) | (fx.Int32(d[2]).shrui(i32(30)) << i32(4)) | (fx.Int32(d[3]).shrui(i32(30)) << i32(6))
    return (e == i32(255)).select(i32(0x7FC00000), (e - i32(13)) << i32(23)).bitcast(fx.Float32)


def _widen2(d0, d1, fmt, sc=None, cf=None):
    """Two dwords of the slab (4 half-precision values) -> one fp32 quad (exact).  q15: sc = _q15_scale of the slot.
    cf (ZMoeConfig.slab_cs): the four channel factors of the quad (powers of two): value i is (integer x sc) x cf[i],
    in that order.  A slot beyond a route's writers loads as 0 and its scale is -2^116 (_q15_scale of 0): the integer
    0 times it is -0 and stays -0 under every factor up to 2^CS_SMAX, where sc x cf first was infinite from a factor
    of 2^12 on (2^16 with a routing weight of 1 / 16 in sc) and 0 x inf a NaN.
    The same count of multiplies; the same bits wherever the value is a normal number."""
    if fmt == "q15":
        el = [(n >> i32(17)).to(fx.Float32) * sc for d in (d0, d1) for n in (fx.Int32(d) << i32(17), fx.Int32(d) << i32(2))]
        if cf is not None:
            el = [el[i] * fx.Float32(fx.Vector(cf)[i]) for i in range(4)]
    elif fmt == "bf16":
        el = [e for d in (d0, d1) for e in ((fx.Int32(d) << i32(16)).bitcast(fx.Float32), (fx.Int32(d) & i32(-65536)).bitcast(fx.Float32))]
    else:
        h = fx.Vector.from_elements([d0, d1], fx.Int32).bitcast(fx.Float16)
        el = [fx.Float16(h[i]).to(fx.Float32) for i in range(4)]
    return fx.Vector.from_elements(el, fx.Float32)


def _absbits(v, mx):
    """Per lane: max(mx, the bit patterns of |v[0..3]|) (fp32 as non-negative integers: ordered as the magnitudes; an
    infinity is 0x7F800000, a NaN is above it)."""
    b = fx.Vector(v).bitcast(fx.Int32)
    for i in range(4):
        mx = fx.max(mx, fx.Int32(b[i]) & i32(0x7FFFFFFF))
    return mx


SLAB_INF = 0x7F800000  # fp32 infinity
SLAB_LOW = (127 - 10) << 23  # 2^-10 as fp32 bits: a reducer whose largest |y| is below it does not trust an f16 slab


def compile_zmoe(cfg: ZMoeConfig):
    """The compute kernel of one configuration -> its launcher (one launch of `grid` workgroups, 256 lanes each).
    In the order of this function:
      kstep, make_sweep             one K step with its pinned schedule; a sweep over K (gate / up, or down) of one pass
      make_phases, piece            what a workgroup does with a piece: gate / up passes into its h scratch, then the
                                    down passes into its slab
      plan_routes .. route_direct   the direct plans (decode): every workgroup derives the tiles from the top-k ids
      drain .. wait_workers         the flags: one plain store per worker, polled by the reducers
      red_span .. make_tail_f       the reduction: a reducer sums its share of y from the slabs
      zmoe, launch                  the kernel: a workgroup's units from its id, then its pieces, then the reduction
    docs/02-the-idea.md: the cut and the plans.  docs/03-the-kernel.md: passes, slabs, flags, the reduction."""
    H, I, K, BM, nm, U = cfg.H, cfg.I, cfg.K, cfg.BM, cfg.nm, cfg.U  # noqa: E741
    FP4, KS, SUB, GSP, XB = cfg.fp4, cfg.KS, cfg.SUB, cfg.GSP, cfg.XB
    GST = H // KS  # weight loads (K steps) of a 16-row block of W1 (gate / up)
    DST = I // KS  # ... of a 16-column block of W2 (down)
    LCTL, NFC = cfg.LCTL, cfg.NFC
    HQ = H // 4  # quads per output row
    RNB = 2  # reducer batches whose loads are in flight together
    RNH = 1  # ... of the half-precision slab (256 slots = 512 quads each; 2 measured the same, first system)
    SB = cfg.slab_bytes
    HALF = cfg.slab_half  # None: fp32 partials; "f16" / "bf16": the pair-packed half-precision slab
    CS = cfg.CS  # ZMoeConfig.slab_cs in a q15 build: the kernel's debug-buffer argument is the address of the tables of channel factors
    CSH = CS_HDR  # ... their header's bytes (a closure constant), then the layer's and the experts' own (cs_tables)
    SROW = H * (2 if HALF else 4)  # bytes of a slab row
    DEADLINE = int(cfg.deadline_s * TICKS_PER_S)
    DIRECT, D1, D2, PL = cfg.direct, cfg.direct1, cfg.direct2, cfg.lds_bytes
    PK = PL + (PLAN_BYTES if D1 else 0)  # LDS behind the ring and the route plan: PACK_BYTES for the packed stores of the "dp" sweep
    PLB = 32  # routes per iteration of the route planner's scans (an iteration costs one LDS round trip)
    E = cfg.E
    PCUT = cfg.pcut  # units; 0: no pass-aligned cut
    MW = mask_words(E)
    FITS = cfg.fit  # sorter plan: the plan tail's sub-tiles
    FIT = cfg.fit and D2  # token plan
    LVT = cfg.LVT
    HPAD = 0x70000000 // (I * 2)  # a row beyond every h scratch (its byte offset stays below 2^31)
    assert HPAD >= BM
    CHAIN = cfg.chain_on  # (closure constants: the compiled-kernel cache does not see module globals)
    CMASK = (1 << ZC.CM_SH) - 1  # chain seams: units of a cut word; its kind above
    STALL = tuple(cfg.stall)
    BAL, BALFB = cfg.bal_on, cfg.bal_fb  # equal-time shares
    COL = cfg.bal_col  # column seams
    ZREG = cfg.ZR  # the accumulators' zero from one scalar register
    WSK = tuple(cfg.wskew)  # debug build: (wavefront mask, microseconds, sites)
    SRS = D2 and cfg.sr_sync  # barrier behind the reads of SC_SR
    SR1 = D1 and cfg.sr_sync  # ... and behind the read of the route plan's error word
    XDBG = tuple(cfg.xdbg)
    RSYNC = cfg.ring_sync  # the reads of a ring slot are complete before the slot is refilled
    SHD = tuple(cfg.shadow)  # the shadow schedule: placement in the shadow of the MFMAs (docs/03-the-kernel.md)
    PAD = int(cfg.pad)  # debug build: s_nop behind the K-step barrier
    SBF = tuple(cfg.SBF)  # the partials off the critical path (cfg.slab_blk)
    RQ = cfg.slab_rq  # block-contiguous slab: 16 B units per row record (0: the row-major slab)
    CBR = RQ // 4  # ... = 64 B pieces (fp32: 16-column blocks; half-precision: pairs of them) per row record
    HK = "hk" in SBF  # the h scratch K32-group-major
    HG = BM * 64  # ... bytes of a K32 group in it: BM rows x 64 B
    KPASS = cfg.kpass  # debug build: per-piece stamps
    FRONT = cfg.frontier  # column-frontier reduction
    PB, FULLG, NRB = cfg.PBITS, H // 64, cfg.NRB  # progress word: count bits; the count of a complete piece; rows per block
    FNAP = 32  # s_sleep units between two polls that found nothing new
    # where a down pass publishes (debug builds, cfg.xdbg: "fw_post" behind the pass's own slab stores, "fw_none" not at
    # all: only "complete"; default "mid": between the K loop and the slab stores)
    FWPOS = "post" if "fw_post" in XDBG else "none" if "fw_none" in XDBG else "mid"
    LSYNC = cfg.lds_sync  # ring_sync's waits for the MXFP4 sweeps and the token reads of an MXFP4 piece, in the source
    ZAP = "zap" in XDBG  # debug build: see chunk_steps
    LDS_ALL = cfg.lds_bytes + (PLAN_BYTES if D1 else 0) + (PACK_BYTES if cfg.pack else 0)

    def bar(site):
        """s_barrier; debug build (cfg.wskew): the wavefronts of the mask then sleep (every barrier of the named kinds:
        p plan, s sweeps, e epilogue, g gate / up -> down, d drain, r reduction)."""
        gpu.barrier()
        if WSK and site in WSK[2]:
            _skew(fx.Int32(gpu.thread_id("x")))

    def skew(tid, site):
        """Debug build (cfg.wskew): the wavefronts of the mask sleep here.  Nothing is emitted otherwise."""
        if not WSK or site not in WSK[2]:
            return
        _skew(tid)

    @flyc.jit
    def _skew(tid):
        ts0 = now()
        while (((i32(WSK[0] if WSK else 0) >> uni(tid // i32(64))) & i32(1)) != i32(0)) & ((now() - ts0) < fx.Int64((WSK[1] if WSK else 0) * (TICKS_PER_S // 1_000_000))):
            rocdl.s_sleep(1)

    # Accumulator i < NPIN lives in AGPRs 4i ..+4, updated in place: no moves.  The last 32 AGPRs stay free: the
    # register allocator keeps about 25 long-lived per-lane vectors (row and LDS offsets) there; with all 256
    # AGPRs pinned it spills them to memory instead (measured).  Accumulators 56 .. 63 (only tiles of 8
    # real row blocks have them) are placed by the allocator, in VGPRs.
    NPIN = 56

    def mfma(wfrag, xfrag, acc, i):
        r = rocdl.mfma_f32_16x16x32_bf16(v4f(), [wfrag, xfrag, raw(acc)])
        return sched_agpr(r, regnum=4 * i) if i < NPIN else r

    def act_mul(gs, us):
        if cfg.act == "silu":
            return silu_mul_batch(gs, us)
        return [gs[i] * us[i] for i in range(4)]

    def kstamp(rkt, bid, tid, slot):  # compile-time switch: nothing is emitted unless cfg.ktime
        if cfg.ktime:
            if isinstance(rkt, (list, tuple)):  # cfg.kpass, inside a piece: (resource, the piece's record)
                rkt = rkt[0]
            if slot == ktime.T_START:
                ktime.ident(rkt, bid, tid)
            if slot == ktime.T_RED_END:
                rocdl.s_waitcnt(vmcnt=0)  # y stores acknowledged
            ktime.stamp(rkt, bid, tid, slot)

    # ---- block-contiguous slab (cfg.slab_blk "sl").  A slab row is cut into records of CBR pieces of 64 B
    #      (fp32: a 16-column block; half-precision: a pair of them) and the 16 rows of a row block lie record by record:
    #        byte of (row r, piece c, 16 B unit q4) = (r // 16) 16 SROW + (c // CBR) CBR 1024 + (r % 16) CBR 64 + (c % CBR) 64 + q4 16
    #      CBR = 1: the 16 rows x 64 B that one store carries are one contiguous KiB.  (CBR = pieces of a row: the row-major slab.)
    #      (Here and in blk_*, "piece" and "unit" are 64 B and 16 B of a slab row: not the piece and unit of the cut.)
    LCB = max(CBR, 1).bit_length() - 1

    def blk_lane(r16, q4):  # a store's per-lane part: row r16 of the block, unit q4 of the piece
        return r16 * i32(CBR * 64) + q4 * i32(16)

    def blk_piece(base, cnt, idx):
        """Byte offset of piece base * cnt + idx (base: DSL value; cnt, idx: Python ints) in its row block."""
        if cnt % CBR == 0:
            return (base * i32(cnt // CBR) + i32(idx // CBR)) * i32(CBR * 1024) + i32((idx % CBR) * 64)
        c = base * i32(cnt) + i32(idx)
        return (c >> i32(LCB)) * i32(CBR * 1024) + (c & i32(CBR - 1)) * i32(64)

    def blk_row0(base, cnt, lp, q):
        """Row 0 of the pieces base * cnt + lp (lp: per lane), unit q (per lane) -> (per-lane part, scalar part)."""
        if cnt % CBR == 0:
            return (lp >> i32(LCB)) * i32(CBR * 1024) + (lp & i32(CBR - 1)) * i32(64) + q * i32(16), base * i32(cnt // CBR * CBR * 1024)
        c = base * i32(cnt) + lp
        return (c >> i32(LCB)) * i32(CBR * 1024) + (c & i32(CBR - 1)) * i32(64) + q * i32(16), i32(0)

    def blk_row(row):  # the row's part
        return (row >> i32(4)) * i32(16 * SROW) + (row & i32(15)) * i32(CBR * 64)

    def blk_unit(u):  # 16 B unit u of a row (fp32: quad; half-precision: slot)
        return (u >> i32(LCB + 2)) * i32(CBR * 1024) + (u & i32(RQ - 1)) * i32(16)
    def kpst(rkt, tid, slot):  # cfg.kpass: stamp `slot` of the piece's record (rkt = (resource, record index))
        if KPASS:
            ktime.put(rkt[0], rkt[1], tid, slot, now())

    def fpub(fr, tid, slab, cnt):
        """cfg.frontier: publish `cnt` 64-column groups of the piece with slab index `slab` (< 0: no piece, nothing is
        stored): ONE plain sc1 store of (epoch << PB) | cnt by thread 0 into the piece's own line of the flag buffer.
        fr = (flags, pcap, epoch, -, -, direct).  The caller has waited for the slab stores it reports (see ZMoeConfig.frontier)."""
        flags, pcap, epoch = fr[0], fr[1], fr[2]
        rf = rsrc(flags, (pcap + fx.max(slab, i32(0)) + i32(2)) * i32(FLAG_STRIDE))
        ok = (tid == i32(0)) & (slab >= i32(0))
        if DIRECT:  # a direct-plan call (decode): its reducers do not read progress words (see the kernel's tail): no store
            ok = ok & (fr[5] == i32(0))
        bst((epoch << i32(PB)) | cnt, rf, ok.select((pcap + i32(1) + slab) * i32(FLAG_STRIDE), i32(OOB)), AUXF)

    # ---- the weight datatype.  One 16 B load per lane = 1 KiB per wavefront = KS of K for one 16-row block:
    #        bf16: 8 values = the operand of ONE MFMA (lane (q4, r): row r, K = c*32 + q4*8 ..+8)
    #        fp4:  32 codes = the operands of SUB = 4 MFMAs; MFMA j takes K = (c*4 + q4)*32 + j*8 ..+8, so a lane
    #              stays inside one 32-wide scale group (layout: shuffle_weight in FlyDSL's tests, as the baseline)
    #      The other MFMA operand (X or h) is read at the same K: column c*KS + q4*(KS/4) + j*8.

    def scale_of(sh, par):
        """The scale operand of a fragment's upconverts: E8M0 byte of block parity `par` -> 2^(e - 127).  sh: the shifted
        scale dword, or a thunk that gives it (cfg.shadow "sc")."""
        sh = sh() if callable(sh) else sh
        e8 = fx.Int32(sh).shrui(i32(8)) if par else fx.Int32(sh)
        return ((e8 & i32(0xFF)) << i32(23)).bitcast(fx.Float32)

    class Pacer:
        """cfg.shadow "sc": items of bookkeeping (closures, in dependency order), emitted one per free MFMA shadow
        (`tick`) and at the latest where a result is needed (`need(n)`: the first n items are emitted)."""

        def __init__(self):
            self.items, self.i = [], 0

        def add(self, fn, slot=0):
            """An item, not emitted by `tick` before MFMA slot `slot` (a value computed long before its use holds a register)."""
            self.items.append((slot, fn))
            return len(self.items)

        def tick(self, t=None):
            if self.i < len(self.items) and (t is None or self.items[self.i][0] <= t):
                self.items[self.i][1]()
                self.i += 1

        def need(self, n=None):
            while self.i < (len(self.items) if n is None else n):
                self.tick()

    def parts(wraw, sh, par, j, sc=None):
        """MFMA operand of K32 sub-step j of a fragment, as the instructions that make it: -> (thunks, build).
        sh: the fragment's scale dword shifted to this K step's bytes; the E8M0 byte of block parity `par` -> 2^(e - 127)."""
        if not FP4:
            return [], lambda vals: _bf16x8(wraw)
        if sc is None and callable(sh):
            sc = scale_of(sh, par)
        if sc is not None:
            d = fx.Int32(fx.Vector(wraw)[j])
        else:
            e8 = fx.Int32(sh).shrui(i32(8)) if par else fx.Int32(sh)
            d, sc = fx.Int32(fx.Vector(wraw)[j]), ((e8 & i32(0xFF)) << i32(23)).bitcast(fx.Float32)
        cvt = [lambda sel=sel: fx.Vector(rocdl.cvt_scalef32_pk_bf16_fp4(T.vec(2, T.bf16), d, sc, sel)).bitcast(fx.Int32)[0] for sel in range(4)]
        return cvt, lambda vals: fx.Vector.from_elements(vals, fx.Int32).bitcast(fx.BFloat16)

    def kstep(acc, ws, af0, afs, ops, afs1=None, bg=None, early=False, pre=None, post=None, bw=False):
        """One K step: acc[f * n + m] += fragment f (ws[f] = weights, scale value, block parity) x operand afs(j)[m]
        for the SUB sub-steps j (af0: the operand of sub-step 0 if it was read ahead).  The schedule is written out
        and pinned (slot = one fragment of one sub-step = n MFMAs):
          - the upconverts of the next slot's fragment sit in front of this slot's MFMAs, spread over them (an
            MFMA occupies the matrix pipe for three issue cycles: the instruction after it is free), so a slot of
            MFMAs lies between an upconvert and the MFMA that reads it (no s_nop) for any n;
          - the operand of the next sub-step is read from LDS one slot early;
          - ops[t]: thunks (asynchronous loads of later K steps, the read-ahead of the next step) behind slot t;
            ops[t, m]: thunks behind MFMA m of slot t (cfg.shadow);
          - afs1 (cfg.shadow "rd"): afs1(j, m) reads the operand of row block m of sub-step j; the reads of the next
            sub-step are then issued one behind each MFMA of the last slot in front of it (early: of the slot before);
          - bg (cfg.shadow "sc"): a Pacer; behind every MFMA that is followed directly by another MFMA (no upconvert,
            no read, no thunk there) one item: the scale factor of the fragment whose upconverts start two slots on,
            else the next item of bg;
          - pre, post (cfg.shadow "u2"): pre = (the operand of slot 0, {fragment: scale factor} of fragments 0
            and 1), made by the step before instead of in front of slot 0; post = a dict whose "parts" gives the
            upconverts of slot 0 of the NEXT step: they are issued over the MFMAs of the last slot like those of any
            other slot, and the operand they build is left in post["cur"];
          - bw (cfg.shadow "bw"): the reads of the LAST sub-step's operand go one slot earlier (as with early), so that
            they are complete at the wait in front of the K-step barrier, which follows the slot in front of that sub-step."""
        acc, afn = list(acc), []
        seq = [(j, f) for j in range(SUB) for f in range(len(ws))]
        scs = {}  # bg: fragment -> its scale factor, computed ahead

        def part_of(t_):
            j_, f_ = seq[t_]
            return parts(*ws[f_], j_, scs.get(f_)) if bg else parts(*ws[f_], j_)

        if pre is not None:
            cur = pre[0]
            scs.update(pre[1])
        else:
            if bg:
                for f_ in range(min(2, len(ws))):  # the first upconverts of fragments 0 and 1 are in front of slot 0
                    scs[f_] = scale_of(ws[f_][1], ws[f_][2])
            th, build = part_of(0)
            cur = build([t() for t in th])
        af = [_bf16x8(a) for a in af0] if af0 else afs(0)
        n = len(af)
        for t, (j, f) in enumerate(seq):
            th, build = part_of(t + 1) if t + 1 < len(seq) else post["parts"]() if post is not None else ([], None)
            vals = []
            jn1 = seq[t + 1][0] if t + 1 < len(seq) else None  # sub-step of the next slot, and of the one after
            jn2 = seq[t + 2][0] if t + 2 < len(seq) else None
            rdj = None if not afs1 else (jn2 if jn2 is not None and jn2 != jn1 else None) if early else (jn1 if jn1 is not None and jn1 != j else None)
            if bw and afs1 and not early:  # the last sub-step's operand one slot earlier, the others as they are
                rdj = jn2 if jn2 == SUB - 1 and jn2 != jn1 else None if jn1 == SUB - 1 else rdj
            cvm = {k * n // len(th) for k in range(len(th))}  # MFMAs with an upconvert in front
            fz = seq[t + 2][1] if t + 2 < len(seq) and seq[t + 2][0] == 0 else None  # fragment whose upconverts start in the next slot
            for m in range(n):
                new = [x() for k, x in enumerate(th) if k * n // len(th) == m]
                if new:
                    vals += new
                    rocdl.sched_barrier(0)
                acc[f * n + m] = mfma(cur, af[m], acc[f * n + m], f * n + m)
                if (t, m) in ops or (rdj is not None and m < n - 1):
                    rocdl.sched_barrier(0)
                    if rdj is not None:
                        afn.append(afs1(rdj, m))
                    for x in ops.get((t, m), []):
                        x()
                elif bg and m < n - 1 and (m + 1) not in cvm:
                    rocdl.sched_barrier(0)
                    if fz is not None and fz not in scs:
                        scs[fz] = scale_of(ws[fz][1], ws[fz][2])
                    else:
                        bg.tick(t)
                    rocdl.sched_barrier(0)
            if afs1:
                if rdj is not None:
                    afn.append(afs1(rdj, n - 1))
                if jn1 is not None and jn1 != j:
                    af, afn = afn, []
            else:
                if jn2 is not None and jn2 != jn1 and len(ws) > 1:
                    afn = afs(jn2)
                if jn1 is not None and jn1 != j:
                    af = afn if len(ws) > 1 else afs(jn1)
            cur = build(vals) if build else None
            for x in ops.get(t, []):
                x()
            rocdl.sched_barrier(0)
        if post is not None:
            post["cur"] = cur
        return acc

    # ---- one sweep over K: acc[fragment][row block] += W[fragment rows, K] x A[rows, K]^T, both phases.
    #        kind "g": A = X (token rows), W = n units of gate and up neurons of W1, K = H; then h = act(gate) * up
    #                  goes to the workgroup's h scratch (global memory, bf16)
    #        kind "d": A = h (the scratch), W = n 16-column blocks of W2, K = the piece's neurons; the fp32 partial
    #                  goes to the private slab (tile + w)
    #      Every load of the loop is an asynchronous load straight into LDS, issued LA K steps (weights, scales) or
    #      LAX - 1 chunks (A) ahead; the only waits are explicit s_waitcnt vmcnt(n), n = the loads that may still be
    #      in flight (loads complete in issue order).
    #        A is the same for the four wavefronts: each loads a quarter of a 128-wide chunk into one of LAX
    #          rotating buffers and all four read it from there; the barrier per chunk is intra-workgroup
    #          synchronization.
    #        Weights (1 KiB per fragment and K step) and fp4 scales (one dword per lane and scale group: the bytes
    #          [K step parity][block parity]) go to a private ring slot (K step % LA); a slot is read into registers
    #          at the end of the step before and refilled behind the MFMAs that consumed it.
    #      The first loads of a pass are issued by the pass before it, in front of its own stores (`enter` for the
    #      first pass), so a pass never waits for its own results to drain.
    DP1F = {}  # cfg.dp1: row blocks -> the chain of the "dp" sweep (make_sweep)
    DPUF = {}  # cfg.dpu: row blocks -> the chain of the plain "d" sweep (make_sweep)

    def make_sweep(kind, n, nme, qp=False, hvis=False, umask=False, nlg=False):
        """umask: a pass of this sweep may be wider than what is left of its piece (the masked remainder pass of the
        8 / 4 / 2 / 1 chains): its surplus fragments are masked per K step, so it keeps the general K step (cfg.shadow "u2")."""
        XB, NFC = cfg.lay(nme)  # the sweep's LDS layout (the build's; with cfg.fit_on: that of the tile's block count)
        GK = kind in ("g", "gk")
        # hvis (chain seams, the D sweep of the tile's owner): h was published by other workgroups (plain stores + one
        # write-back fence each): staged with sc1 loads.  Any other sweep reads its own workgroup's stores: plain loads.
        AUXH = AUX_SC1 if hvis else 0
        # kind "gk" (MXFP4, one row block): the K-SPLIT gate / up pass of ONE unit.  Every wavefront carries all 8
        # fragments of the unit (4 neuron blocks x gate, up) through its own quarter of K (the caller passes k0, k1
        # per wavefront), stages its own operand chunks (all four K32 groups) into the free half of its ring slots,
        # so there is no barrier in the loop; the epilogue sums the four partial accumulators through LDS.
        KSP = kind == "gk"
        # (cfg.kbytes: also n = 2: wavefronts 2 u, 2 u + 1 carry the 8 fragments of unit u through the two halves of K)
        assert not KSP or (n in (1, 2) and nme == 1 and (cfg.ksplit or cfg.KB)) and (n == 1 or cfg.KB)
        # kind "dp" (MXFP4): the D sweep of a piece of exactly ONE unit (64 neurons = half of a 128-wide K step) of a
        # tile with ONE real row (decode, M = 1).  A plain D step would upconvert and multiply the masked half of
        # every load, and 15 of 16 rows of every MFMA and store are padding.  Here one load carries the real halves
        # of TWO column blocks (lanes q4 < 2: the even block, q4 >= 2: the odd one); the operand is h of row 0 in
        # MFMA row 0 for the lower K half and in MFMA row 1 for the upper one, so ONE MFMA gives the even block in
        # row 0 and the odd block in row 1; and the 8 x 2 result rows of a pass leave in one store (packed through
        # LDS).  Per pass and wavefront: 8 loads, 128 upconverts, 32 MFMAs, 1 store instead of 16, 256, 64, 16.
        PR = kind == "dp"
        assert not PR or (FP4 and nme == 1 and n % 2 == 0 and 4 <= n <= 16 and cfg.pack)
        NF = 8 if KSP else 2 * n if GK else n // 2 if PR else n  # weight fragments (16-row blocks of W; "dp": pairs of them) a wavefront carries
        PAIR = KSP or n % 2 == 0  # the wavefront's blocks are (even, odd) pairs: they share one scale group
        NS = (NF if PR else NF // 2 if PAIR else NF) if FP4 else 0  # scale groups
        NA, NR = NF * (1 if PR else nme), NF + NS
        STEPS, SCK, ROWB = (GST, cfg.SCK1, H * 2) if GK else (DST, cfg.SCK2, I * 2)
        # the operand in memory: bytes between its rows, and between the K32 groups of a row.  X and the row-major h
        # scratch: [row][K]; the K32-major h scratch (cfg.slab_blk "hk", D sweeps): [K32 group][row][64 B]
        RW, KG = (64, HG) if HK and not GK else (ROWB, 64)
        NSO = -(-NS // 4)  # scale loads per K step: 4 scale groups each
        OPS = NF + NSO  # loads per K step: weights, then scales; plus SN per chunk
        SN = 4 * nme if KSP else nme  # operand loads per chunk ("gk": the four K32 groups)
        KX0, KX1 = 8192, 12288  # "gk": private operand buffer / exchange cells in the unused half of a ring slot's weights
        # qp: a gate / up pass that sums K in four quarters, as the K-split pass does (the same bits)
        QP = qp
        assert not QP or (GK and not KSP and nme == 1 and cfg.ksplit)
        QS = GST // 4  # K steps per quarter
        assert not QP or (GSP == 1 and 2 * NA <= NPIN)
        # LDS layout of the sweep: LAX operand chunk buffers, then the ring (LA K steps x 4 wavefronts x SLOT; scales
        # at SCO in a slot).  The bytes in flight per wavefront are LA * NF KiB.  (A deeper lookahead for narrow
        # G sweeps, 8 / 4 K steps, measured no gain at the rule's grid (first system) and is not in this file;
        # cfg.nla, below, deepens the ring of the remainder sweeps.)
        EARLY = FP4 and NF >= 2
        LA, LAX, SLOT, SCO = cfg.LA, _LAX, cfg._slot(NFC), NFC * 1024
        # cfg.nla: the plain remainder sweeps of 1, 2, 4 units of a one-block tile: a deeper ring and as many chunk buffers
        # (loads return in issue order: the operand chunk must be as far ahead as the weights), slots of NF fragments
        NLA = cfg.nla_la(n, nme, nlg) if kind == "g" and not qp else 0  # (nlg: the gated chain of nla="gate1")
        if NLA:
            LA = LAX = NLA
            NFC = NF  # (no spare fragment in a slot: the zap debug builds leave these sweeps alone)
            SLOT, SCO = cfg._slot(NF), NF * 1024
            assert LAX * XB + LA * 4 * SLOT <= cfg.lds_bytes and FP4 and nme == 1
        WOFF = LAX * XB
        XP = EARLY  # loads issued across the pass boundaries (lin): no out-of-range lookahead at the end of a pass
        PST = n if GK else 1  # pass id step (G: first unit; D: column pass)
        NW = (LA - 1) * OPS  # in flight at most when the next K step is read
        NST = n * nme if GK else 1 if PR else NA // 2 if HALF else NA  # stores of the epilogue
        assert NF <= NFC and NW <= 63 and (GK or not FP4 or PAIR) and (not KSP or XP)
        NSLOT = SUB * NF  # MFMA groups of a K step

        def blocks(p, v):
            """-> (16-row blocks of W behind the fragments, scale groups (block // 2), per fragment (scale, block
            parity; None: the wavefront's own parity, v & 1))."""
            if PR:  # fragment f = the column blocks cb0 + 2 f (lanes q4 < 2) and cb0 + 2 f + 1 (q4 >= 2) = scale group f
                cb0 = (p * i32(4) + v) * i32(n)
                return [cb0 + i32(2 * f) for f in range(NF)], [cb0 // i32(2) + i32(f) for f in range(NF)], [(f, 0) for f in range(NF)]
            if not GK:  # p = column pass: 16-column blocks (p * 4 + v) * n ..+n of W2
                cb0 = (p * i32(4) + v) * i32(n)
                return [cb0 + i32(nb) for nb in range(n)], [cb0 // i32(2) + i32(q) for q in range(n // 2)], [(nb // 2, nb % 2) for nb in range(n)]
            if KSP:  # p = the unit: all of its 4 neuron blocks (2 pairs), for every wavefront (n = 2: unit p + v // 2)
                pu = p + v // i32(2) if n == 2 else p
                blks = [i32(gu * (I // 16)) + pu * i32(4) + i32(nb) for nb in range(4) for gu in range(2)]
                return blks, [i32(gu * (I // 32)) + pu * i32(2) + i32(i) for i in range(2) for gu in range(2)], [(i * 2 + gu, d) for i in range(2) for d in range(2) for gu in range(2)]
            # p = first unit: of its 4n neuron blocks the wavefront owns block v (n = 1) or the pairs v, v + 4, ..
            nbs = [(v + i32(4 * i)) * i32(2) + i32(d) for i in range(n // 2) for d in range(2)] if PAIR else [v]
            blks = [i32(gu * (I // 16)) + p * i32(4) + nb for nb in nbs for gu in range(2)]
            if PAIR:
                return blks, [i32(gu * (I // 32)) + p * i32(2) + v + i32(4 * i) for i in range(n // 2) for gu in range(2)], [(i * 2 + gu, d) for i in range(n // 2) for d in range(2) for gu in range(2)]
            return blks, [blk // i32(2) for blk in blks], [(f, None) for f in range(NF)]

        # LDS positions are relative to the pass: its k-th K step uses ring slot k % LA, its k-th chunk buffer
        # k % LAX.  The loop carries the bases in rotation, so every address is a register plus a constant.
        def slot0(L, k, v):  # ring slot k of wavefront v
            return L + i32(WOFF + k * 4 * SLOT) + v * i32(SLOT)

        def buf0(L, k, v):  # my quarter (K32 group v) of row block 0 in chunk buffer k ("gk": my own buffer k)
            if KSP:
                return slot0(L, k, v) + i32(KX0)
            return L + i32(k * XB) + v * i32(1024)

        def lin(p, rel, S, pend):
            """Step `rel` (>= 0) of the linear sequence of K steps that starts at the first step of pass p and runs
            on through the passes behind it (S steps each) -> (passes ahead, step in that pass, that pass exists)."""
            q = i32(0)
            for j in range(1, (1 if GK and GST >= max(LA, LAX) else max(LA, LAX)) + 1):
                q = q + (rel >= S * i32(j)).select(i32(1), i32(0))
            return q, rel - q * S, (p + q * i32(PST)) < pend

        def unit_ok(f, um):
            """G: fragment f of the pass that starts at unit um[0] belongs to a unit of the piece (< um[1]).  A pass
            may be wider than what is left of the piece: the fragments of the units behind its end load nothing
            (zeros) and store nothing."""
            if um is None or not GK or KSP:
                return None
            pt, uend, v = um
            return (pt + (i32(2 * (f // 4)) + v // i32(2) if PAIR else i32(0))) < uend

        def issue(c, c0, sbase, k0, k1, go, lane, blks, sgrp, rw, rs, dp=None, um=None):
            """Weights, then scales, of K step c into the ring slot at sbase: one thunk per load; K outside
            [k0, k1): zeros.  Per lane only the masked lane offset (one vector for all weight loads); the position
            in W is the scalar offset (out of range for the fragments of a unit behind the piece: um).  The scale
            load: lanes 16q ..+16 fetch the 256 B of scale group q."""
            q4, l16 = lane // i32(16), lane % i32(16)
            g32 = c * i32(4) + q4 if FP4 else c
            ok = (g32 >= k0) & (g32 < k1)
            ok = ok if go is None else ok & go
            vo = ok.select(lane * i32(16), i32(OOB))
            if PR:  # every lane is real: K32 group k0 + (q4 & 1) of block 2 f + (q4 >> 1) (the next block: STEPS KiB on)
                ok = (c == k0 // i32(4)) if go is None else (c == k0 // i32(4)) & go
                vo = ok.select(((k0 % i32(4)) + (q4 & i32(1))) * i32(256) + l16 * i32(16) + (q4 >> i32(1)) * i32(STEPS * 1024), i32(OOB))
            if dp is not None:  # the pass dp passes ahead: its blocks and scale groups
                dblk, dsg = dp * i32(4 * n), dp * i32(2 * n)
                blks, sgrp = [b + dblk for b in blks], [g_ + dsg for g_ in sgrp]
            def woff(f):
                off, uok = (blks[f] * i32(STEPS) + c) * i32(1024), unit_ok(f, um)
                return off if uok is None else uok.select(off, i32(OOB))

            lds = [lambda f=f: dma(rw, sbase + i32(f * 1024), vo, woff(f), 16, AUXW) for f in range(NF)]
            if not FP4:
                return lds

            # a scale dword serves the K steps c & ~1 and c | 1: fetched for the even one (and for the first of a
            # pass), for all lanes if either step holds K of the pass
            fetch = (((c % i32(2)) == i32(0)) | (c == c0)) & ((c // i32(2)) * i32(8) + i32(8) > k0) & ((c // i32(2)) * i32(8) < k1)
            fetch = fetch if go is None else fetch & go

            def scales(o):
                grp = sgrp[o * 4]
                for q in range(1, min(4, NS - o * 4)):
                    grp = (q4 == i32(q)).select(sgrp[o * 4 + q], grp)
                oks = fetch & (q4 < i32(NS - o * 4))
                dma(rs, sbase + i32(SCO + o * 1024), oks.select(grp * i32(SCK * 256) + l16 * i32(16), i32(OOB)), (c // i32(2)) * i32(256), 16, AUXW)

            return lds + [lambda o=o: scales(o) for o in range(NSO)]

        def svec(sw, lane, k0):  # where a lane reads its scale dword in the ring slot at sw
            if PR:  # the dword of (K32 group k0 + (q4 & 1), row l16)
                return sw + (((k0 % i32(4)) + ((lane // i32(16)) & i32(1))) * i32(16) + lane % i32(16)) * i32(4)
            return sw + lane * i32(4)

        def take(vw, sw, lane, k0):  # the ring slot at vw (per lane) / sw (scalar) -> registers
            vs = svec(sw, lane, k0)
            return [lds_ld(vw, f * 1024, v4i(), 16) for f in range(NF)] + [lds_ld(vs, SCO + q * 256) for q in range(NS)]

        def stage(xi, xbase, k0, k1, go, rowv, ra, v, mi):  # my quarter of chunk xi (K = 128 xi ..+128), row block mi
            if KSP:  # all four K32 groups of the chunk, into my own buffer
                for q in range(4):
                    k32 = xi * i32(4) + i32(q)
                    ok = (k32 >= k0) & (k32 < k1)
                    ok = ok if go is None else ok & go
                    dma(ra, xbase + i32(mi * 4096 + q * 1024), rowv[mi][0], ok.select(k32 * i32(64) + i32(rowv[mi][1]), i32(OOB)))
                return
            k32 = xi * i32(4) + v  # K32 group v
            ok = (k32 >= k0) & (k32 < k1)  # outside (and rows beyond the resource: padding): zeros
            ok = ok if go is None else ok & go
            dma(ra, xbase + i32(mi * 4096), rowv[mi][0], ok.select(k32 * i32(KG) + i32(rowv[mi][1]), i32(OOB)), 16, AUXH)

        def row_offsets(rows, lane):
            """Byte offset of a lane's 16 B in row block mi, K32 group 0 -> (per lane, constant).  rows: a list of
            per-lane rows (tokens), or one per-lane row r: block mi holds row r + 16 mi (the displacement is a
            scalar operand of the load, not one more vector per block)."""
            q16 = (lane // i32(16)) * i32(16)
            if isinstance(rows, (list, tuple)):
                return [(rows[mi] * i32(RW) + q16, 0) for mi in range(nme)]
            return [(rows * i32(RW) + q16, mi * 16 * RW) for mi in range(nme)]

        def step_loads(xi, c, s, sw, sx, k0, k1, rowv, ra, rw, rs, lane, v, blks, sgrp, p, pend):
            """The loads issued during K step c (step s of chunk xi) -> ({slot: thunks}, stage thunks), in issue
            order.  Weights and scales of K step c + LA go into the ring slot of step c (sw), spread evenly (the
            four wavefronts run in lockstep and share one memory pipe) over the slots up to the step boundary.
            The stage thunks load my quarter of the chunk that takes over buffer sx: EARLY: chunk xi + LAX, issued
            behind the boundary (the buffer of chunk xi is free then); else chunk xi + LAX - 1 in front of the
            first step's loads."""
            if XP:
                # the loads are a steady stream over the pass boundaries: LA K steps / LAX chunks ahead in the linear
                # sequence of the chain of passes (behind the last pass: nothing, out-of-range loads)
                x0 = k0 // i32(4)
                S = (k1 + i32(3)) // i32(4) - x0
                qx, relx, okx = lin(p, xi - x0 + i32(LAX), S, pend)
                st = [lambda mi=mi: stage(x0 + relx, sx, k0, k1, okx, rowv, ra, v, mi) for mi in range(nme if s == 0 else 0)]
                qw, relw, okw = lin(p, c - x0 * i32(GSP) + i32(LA), S * i32(GSP), pend)
                wl = issue(x0 * i32(GSP) + relw, x0 * i32(GSP), sw, k0, k1, okw, lane, blks, sgrp, rw, rs, qw, (p + qw * i32(PST), pend, v))
            else:
                st = [lambda mi=mi: stage(xi + i32(LAX if EARLY else LAX - 1), sx, k0, k1, None, rowv, ra, v, mi) for mi in range(nme if s == 0 else 0)]
                wl = issue(c + i32(LA), k0 // i32(4) * i32(GSP), sw, k0, k1, None, lane, blks, sgrp, rw, rs)
            lds = ([] if EARLY else [(0, x) for x in st]) + [(0 if EARLY else min(f, NF - 1), ld) for f, ld in enumerate(wl)]
            ops = {}
            for k, (tmin, ld) in enumerate(lds):
                ops.setdefault(max(tmin, k * (TW + 1 if EARLY else NSLOT) // len(lds)), []).append(ld)
            return ops, st

        def step_loads_sc(xi, c, sw, sx, k0, k1, rowv, ra, rw, rs, lane, v, blks, sgrp, p, pend):
            """cfg.shadow "sc": step_loads (the XP form: MXFP4, a K step is a chunk) with what the loads need computed
            item by item by a Pacer -> (pacer, {slot: thunks}, stage thunks).  The same loads in the same order; the
            ring loads start at slot S0 instead of slot 0.  An offset that is out of range in step_loads (OOB) is
            here `offset | OOB` (one mask per condition instead of a compare whose flag would have to stay live from
            load to load: the compiler then computes the offsets of all those loads in front of the first)."""
            X, pc = {"wo": {}, "so": {}}, Pacer()
            x0 = k0 // i32(4)
            S = (k1 + i32(3)) // i32(4) - x0
            q4, l16 = lane // i32(16), lane % i32(16)
            S0 = min(4, (TW + 1) // 3)
            wslot = [S0 + k * (TW + 1 - S0) // OPS for k in range(OPS)]  # slots of the ring loads
            nq = nme  # MFMAs of a slot

            def lin_items(key, rel):
                def a():
                    X[key + "r"], X[key + "q"] = rel(), i32(0)

                pc.add(a)
                for j in range(1, (1 if GK and GST >= max(LA, LAX) else max(LA, LAX)) + 1):
                    pc.add(lambda j=j: X.__setitem__(key + "q", X[key + "q"] + (X[key + "r"] >= S * i32(j)).select(i32(1), i32(0))))
                pc.add(lambda: X.__setitem__(key + "rel", X[key + "r"] - X[key + "q"] * S))
                pc.add(lambda: X.__setitem__(key + "ok", (p + X[key + "q"] * i32(PST)) < pend))

            # weights and scales of K step c + LA of the chain (issue)
            lin_items("w", lambda: c - x0 + i32(LA))

            def i_ok0():
                cc = X["c"] = x0 + X["wrel"]
                X["g32"] = cc * i32(4) + q4
                X["ok0"] = X["g32"] >= k0

            def i_ok():
                X["okv"] = (X["ok0"] & (X["g32"] < k1)) & X["wok"]

            def i_vo():
                X["vo"] = X["okv"].select(lane * i32(16), i32(OOB))
                dblk, dsg = X["wq"] * i32(4 * n), X["wq"] * i32(2 * n)
                X["blks"], X["sgrp"] = [b + dblk for b in blks], [g_ + dsg for g_ in sgrp]
                X["um"], X["mk"] = (p + X["wq"] * i32(PST), pend, v), {}

            def mask(f):  # 0, or OOB for a fragment of a unit behind the piece
                key = f // 4 if PAIR else 0
                if key not in X["mk"]:
                    uok = unit_ok(f, X["um"])
                    X["mk"][key] = None if uok is None else uok.select(i32(0), i32(OOB))
                return X["mk"][key]

            def woff(f):
                if f not in X["wo"]:
                    off, mk = (X["blks"][f] * i32(STEPS) + X["c"]) * i32(1024), mask(f)  # (LLVM: X["wb"] * 1024 + a constant)
                    X["wo"][f] = off if mk is None else off | mk
                return X["wo"][f]

            def s_ok0():
                k32 = X["k32"] = (x0 + X["xrel"]) * i32(4) + v
                X["sok"] = ((k32 >= k0) & (k32 < k1)) & X["xok"]

            def s_ok():
                X["sb"], X["smk"] = X["k32"] * i32(KG), X["sok"].select(i32(0), i32(OOB))

            pc.add(i_ok0)
            pc.add(i_ok)
            pc.add(i_vo)
            pc.add(lambda: [mask(f) for f in range(NF)])
            lin_items("x", lambda: xi - x0 + i32(LAX))  # my quarter of chunk xi + LAX of the chain (stage)
            pc.add(s_ok0)
            pc.add(s_ok)
            pc.add(lambda: X.__setitem__("wb", X["blks"][0] * i32(STEPS) + X["c"]), wslot[0] - 2)
            n_w = [pc.add(lambda f=f: woff(f), wslot[f] - 1) for f in range(NF)]

            def wload(f):
                pc.need(n_w[f])
                dma(rw, sw + i32(f * 1024), X["vo"], woff(f), 16, AUXW)

            # (the K step of the chain is never negative: & and >> for the % 2 and // 2 of step_loads)
            def f_a():
                cc = X["c"]
                X["f1"] = ((cc & i32(1)) == i32(0)) | (cc == x0)

            def f_b():
                X["c8"] = (X["c"] >> i32(1)) * i32(8)
                X["f2"] = X["c8"] + i32(8) > k0

            def f_c():
                X["fetch"] = (X["f1"] & (X["f2"] & (X["c8"] < k1))) & X["wok"]

            def f_v(o):  # per lane: where scale group q4 of load o lies
                grp = X["sgrp"][o * 4]
                for q in range(1, min(4, NS - o * 4)):
                    grp = (q4 == i32(q)).select(X["sgrp"][o * 4 + q], grp)
                X["sv", o] = grp * i32(SCK * 256) + l16 * i32(16)

            def f_w(o):
                X["sw", o] = (X["fetch"] & (q4 < i32(NS - o * 4))).select(X["sv", o], i32(OOB))

            pc.add(f_a, wslot[NF] - 3)
            pc.add(f_b, wslot[NF] - 3)
            pc.add(f_c, wslot[NF] - 3)
            n_s = []
            for o in range(NSO):
                pc.add(lambda o=o: f_v(o), wslot[NF + o] - 2)
                n_s.append(pc.add(lambda o=o: f_w(o), wslot[NF + o] - 1))

            def scales(o):
                pc.need(n_s[o])
                dma(rs, sw + i32(SCO + o * 1024), X["sw", o], (X["c"] >> i32(1)) * i32(256), 16, AUXW)

            wl = [lambda f=f: wload(f) for f in range(NF)] + [lambda o=o: scales(o) for o in range(NSO)]

            def soff(mi):
                if rowv[mi][1] not in X["so"]:
                    X["so"][rowv[mi][1]] = (X["sb"] + i32(rowv[mi][1])) | X["smk"]
                return X["so"][rowv[mi][1]]

            n_x = [pc.add(lambda mi=mi: soff(mi), TW + (mi * NF * nq // nme) // nq if SPREAD_ST else TW) for mi in range(nme)]

            def stg(mi):
                pc.need(n_x[mi])
                dma(ra, sx + i32(mi * 4096), rowv[mi][0], soff(mi), 16, AUXH)

            st = [lambda mi=mi: stg(mi) for mi in range(nme)]
            ops = {}
            for k, ld in enumerate(wl):
                ops.setdefault(wslot[k], []).append(ld)
            return pc, ops, st

        def prologue(L, p, k0, k1, go, rows, ra, rw, rs, lane, v, pend=None):
            blks, sgrp, _ = blocks(p, v)
            x0, rowv = k0 // i32(4), row_offsets(rows, lane)
            if XP:  # the first LAX chunks / LA K steps of the chain that starts with pass p
                S = (k1 + i32(3)) // i32(4) - x0
                # in the order of the loop (K step, then its chunk): the wait counts of the loop hold from step 0
                assert LA == LAX
                for d in range(LA):
                    q, rel, ok = lin(p, i32(d), S * i32(GSP), pend)
                    for ld in issue(x0 * i32(GSP) + rel, x0 * i32(GSP), slot0(L, d, v), k0, k1, ok, lane, blks, sgrp, rw, rs, q, (p + q * i32(PST), pend, v)):
                        ld()
                    for mi in range(nme):
                        stage(x0 + rel, buf0(L, d, v), k0, k1, ok, rowv, ra, v, mi)
                return
            for d in range(LAX if EARLY else LAX - 1):
                for mi in range(nme):
                    stage(x0 + i32(d), buf0(L, d, v), k0, k1, go, rowv, ra, v, mi)
            for d in range(LA):
                for ld in issue(x0 * i32(GSP) + i32(d), x0 * i32(GSP), slot0(L, d, v), k0, k1, go, lane, blks, sgrp, rw, rs):
                    ld()

        # cfg.slab_blk "pr": the stores of a pair of column blocks carry whole 128 B row records (fp32 slab, 128 B records)
        PAIRED = "pr" in SBF and kind == "d" and not HALF and n % 2 == 0

        def epilogue(acc, p, v, r16, q4, real, ro, L, lane, pend):
            if PR:
                # rows 0 (even block) and 1 (odd block) of the NF accumulators -> 64 cells of 16 B in LDS, in column
                # order (cell = fragment * 8 + row * 4 + q4); read back one cell per lane: one store of 1 KiB
                base = L + i32(PK) + v * i32(1024)
                cell = (r16 < i32(2)).select(base + (r16 * i32(4) + q4) * i32(16), L + i32(PK + 4096) + v * i32(16))
                for f in range(NF):
                    lds_st(cell, f * 128, acc[f], 16)
                wait_lgkm0()
                if HALF:  # lane (fragment f = pair of blocks, q4): the cells of rows 0 (even block) and 1 (odd block) -> one slot
                    l32 = lane % i32(32)
                    cl = base + ((l32 // i32(4)) * i32(8) + l32 % i32(4)) * i32(16)
                    pk = _pack_half(lds_ld(cl, 0, v4f(), 16), lds_ld(cl, 64, v4f(), 16), HALF)
                    if RQ:  # block-contiguous slab: row 0 of the pairs (p 4 + v) n / 2 + l32 // 4
                        vo, so = blk_row0(p * i32(4) + v, n // 2, l32 // i32(4), l32 % i32(4))
                        bst(pk, ro, (lane < i32(2 * n)).select(vo, i32(OOB)), AUXS, so)
                        return
                    bst(pk, ro, (lane < i32(2 * n)).select(l32 * i32(16), i32(OOB)), AUXS, ((p * i32(4) + v) * i32(n // 2)) * i32(64))
                    return
                pk = lds_ld(base + lane * i32(16), 0, v4f(), 16)
                if RQ:  # block-contiguous slab: row 0 of the column blocks (p 4 + v) n + lane // 4
                    vo, so = blk_row0(p * i32(4) + v, n, lane // i32(4), lane % i32(4))
                    bst(pk, ro, vo if n == 16 else (lane < i32(4 * n)).select(vo, i32(OOB)), AUXS, so)
                    return
                col = ((lane // i32(4)) * i32(16) + (lane % i32(4)) * i32(4)) * i32(4)  # lanes beyond the wavefront's n blocks: no cell
                bst(pk, ro, col if n == 16 else (lane < i32(4 * n)).select(col, i32(OOB)), AUXS, ((p * i32(4) + v) * i32(n * 16)) * i32(4))
                return
            if not GK and HALF:  # blocks (2 i, 2 i + 1) of the wavefront = one 32-column pair: 64 B per row, 16 B per lane
                # The conversions only take VGPRs.  Used as they leave the loop, the accumulators become VGPR values at
                # the loop's exit: all NA of them at once (4 NA VGPRs live at the start of the epilogue), and where the
                # trip count is a constant (the owner's sweep of a chain tile) the exit copy lands in the loop's latch
                # and pulls the loop-carried accumulators themselves into VGPRs.  Pinned again here, the exit
                # values stay in their AGPRs and each is read out where its pair is converted.
                acc = [sched_agpr(raw(a_), regnum=4 * i_) if i_ < NPIN else a_ for i_, a_ in enumerate(acc)]
                lane_h = blk_lane(r16, q4) if RQ else r16 * i32(SROW) + q4 * i32(16)
                if "pr" in SBF and n % 4 == 0:
                    # cfg.slab_blk "pr", pair-packed slab: row records of 128 B = two slots (four column
                    # blocks).  The stores of two adjacent slots carry rows 0 .. 7 and rows 8 .. 15 of both, as the fp32
                    # stores below do: each one contiguous KiB of whole lines.
                    lane_p = (r16 & i32(7)) * i32(128) + (r16 >> i32(3)) * i32(64) + q4 * i32(16)
                    offs = []
                    for mi in range(nme):
                        rm = real[mi].select(i32(1), i32(0))
                        offs.append([(dpp(rm, 0x118, rm, 0b1100) != i32(0)).select(lane_p, i32(OOB)), (dpp(rm, 0x108, rm, 0b0011) != i32(0)).select(lane_p, i32(OOB))])
                    for i in range(n // 4):
                        for mi in range(nme):
                            ev = fx.Vector(_pack_half(acc[4 * i * nme + mi], acc[(4 * i + 1) * nme + mi], HALF))
                            od = fx.Vector(_pack_half(acc[(4 * i + 2) * nme + mi], acc[(4 * i + 3) * nme + mi], HALF))
                            lo = fx.Vector.from_elements([dpp(od[k], 0x118, ev[k], 0b1100) for k in range(4)], fx.Int32)
                            hi = fx.Vector.from_elements([dpp(ev[k], 0x108, od[k], 0b0011) for k in range(4)], fx.Int32)
                            soff = ((p * i32(4) + v) * i32(n // 4) + i32(i)) * i32(2048) + i32(mi * 16 * SROW)
                            bst(lo, ro, offs[mi][0], AUXS, soff)
                            bst(hi, ro, offs[mi][1], AUXS, soff + i32(1024))
                        rocdl.sched_barrier(0)  # two pairs' conversions at a time: bounds the live VGPRs
                    return
                for i in range(n // 2):
                    for mi in range(nme):
                        soff = ((p * i32(4) + v) * i32(n // 2) + i32(i)) * i32(64) + i32(mi * 16 * SROW)
                        if RQ:  # block-contiguous slab: the pair's 16 rows x 64 B, record by record
                            soff = blk_piece(p * i32(4) + v, n // 2, i) + i32(mi * 16 * SROW)
                        bst(_pack_half(acc[2 * i * nme + mi], acc[(2 * i + 1) * nme + mi], HALF), ro, real[mi].select(lane_h, i32(OOB)), AUXS, soff)
                    rocdl.sched_barrier(0)  # one pair's conversions at a time: bounds the live VGPRs
                return
            if not GK and PAIRED:
                # cfg.slab_blk "pr": row records of 128 B = the 32 columns of a pair of column blocks.  The
                # two stores of a pair carry rows 0 .. 7 and rows 8 .. 15 of BOTH blocks, each one contiguous KiB of
                # whole lines: lanes r16 < 8 keep the even block, lanes r16 >= 8 take the odd block of the row 8 lanes
                # away (one v_mov_b32_dpp per dword: a rotation inside the 16-lane row, selected by the bank mask).
                lane_p = (r16 & i32(7)) * i32(128) + (r16 >> i32(3)) * i32(64) + q4 * i32(16)
                offs = []
                for mi in range(nme):
                    rm = real[mi].select(i32(1), i32(0))
                    offs.append([(dpp(rm, 0x118, rm, 0b1100) != i32(0)).select(lane_p, i32(OOB)),  # lanes >= 8: is row r16 - 8 real?
                                 (dpp(rm, 0x108, rm, 0b0011) != i32(0)).select(lane_p, i32(OOB))])  # lanes < 8: is row r16 + 8 real?
                for i in range(n // 2):
                    for mi in range(nme):
                        ev = fx.Vector(acc[2 * i * nme + mi]).bitcast(fx.Int32)
                        od = fx.Vector(acc[(2 * i + 1) * nme + mi]).bitcast(fx.Int32)
                        lo = fx.Vector.from_elements([dpp(od[k], 0x118, ev[k], 0b1100) for k in range(4)], fx.Int32)
                        hi = fx.Vector.from_elements([dpp(ev[k], 0x108, od[k], 0b0011) for k in range(4)], fx.Int32)
                        soff = ((p * i32(4) + v) * i32(n // 2) + i32(i)) * i32(2048) + i32(mi * 16 * SROW)
                        bst(lo, ro, offs[mi][0], AUXS, soff)
                        bst(hi, ro, offs[mi][1], AUXS, soff + i32(1024))
                    rocdl.sched_barrier(0)  # one pair at a time: bounds the live VGPRs
                return
            if not GK:
                if RQ:  # block-contiguous slab: the 16 rows x 64 B of a column block, record by record
                    lane_d = blk_lane(r16, q4)
                    for nb in range(n):
                        for mi in range(nme):
                            bst(acc[nb * nme + mi], ro, real[mi].select(lane_d, i32(OOB)), AUXS, blk_piece(p * i32(4) + v, n, nb) + i32(mi * 16 * SROW))
                    return
                lane_d = (r16 * i32(H) + q4 * i32(4)) * i32(4)  # per lane; block, column block: scalar
                for nb in range(n):
                    for mi in range(nme):
                        soff = (((p * i32(4) + v) * i32(n) + i32(nb)) * i32(16) + i32(mi * 16 * H)) * i32(4)
                        bst(acc[nb * nme + mi], ro, real[mi].select(lane_d, i32(OOB)), AUXS, soff)
                return
            if KSP:
                # the partial sums of the four K quarters meet in LDS (cells of wavefront w, fragment f: the free
                # quarter of its ring slot f // 4); wavefront v then owns neuron block v: fragments 2 v (gate), 2 v + 1 (up)
                for f in range(NF):
                    lds_st(slot0(L, f // 4, v) + lane * i32(16), KX1 + (f % 4) * 1024, acc[f], 16)
                wait_lgkm0()
                bar("e")
                if n == 2:
                    # wavefront v = 2 u + d owns the neuron blocks 2 d, 2 d + 1 of unit u: fragments 4 d + 2 b + gu (ring
                    # slot d of the cells, cell 2 b + gu); the two partial sums are those of the wavefronts 2 u, 2 u + 1
                    d_, vb = v % i32(2), v - v % i32(2)
                    for b_ in range(2):
                        tot = []
                        for gu in range(2):
                            cell = L + i32(WOFF + KX1) + d_ * i32(4 * SLOT) + vb * i32(SLOT) + i32((2 * b_ + gu) * 1024) + lane * i32(16)
                            rd = [fx.Vector(lds_ld(cell, w_ * SLOT, v4f(), 16)) for w_ in range(2)]
                            tot.append(rd[0] + rd[1])  # fixed order: K half 0, 1
                        hs = act_mul([tot[0][i] for i in range(4)], [tot[1][i] for i in range(4)])
                        pk = fx.Vector.from_elements([pack_bf16x2(hs[0], hs[1]), pack_bf16x2(hs[2], hs[3])], fx.Int32)
                        bst(pk, ro, real[0].select((r16 * i32(I) + q4 * i32(4)) * i32(2), i32(OOB)), 0, ((p * i32(4) + v * i32(2) + i32(b_)) * i32(16)) * i32(2))
                    return
                tot = []
                for gu in range(2):
                    cell = L + i32(WOFF + KX1) + (v // i32(2)) * i32(4 * SLOT) + ((v % i32(2)) * i32(2) + i32(gu)) * i32(1024) + lane * i32(16)
                    rd = [fx.Vector(lds_ld(cell, w_ * SLOT, v4f(), 16)) for w_ in range(4)]
                    tot.append(((rd[0] + rd[1]) + rd[2]) + rd[3])  # fixed order: K quarter 0, 1, 2, 3
                hs = act_mul([tot[0][i] for i in range(4)], [tot[1][i] for i in range(4)])
                pk = fx.Vector.from_elements([pack_bf16x2(hs[0], hs[1]), pack_bf16x2(hs[2], hs[3])], fx.Int32)
                if HK:  # K32-major h scratch: neuron block p 4 + v = half v & 1 of the K32 group p 2 + v // 2
                    bst(pk, ro, real[0].select(r16 * i32(64) + q4 * i32(8), i32(OOB)), 0, (p * i32(2) + (v >> i32(1))) * i32(HG) + (v & i32(1)) * i32(32))
                    return
                bst(pk, ro, real[0].select((r16 * i32(I) + q4 * i32(4)) * i32(2), i32(OOB)), 0, ((p * i32(4) + v) * i32(16)) * i32(2))
                return
            nbs = [(v + i32(4 * i)) * i32(2) + i32(d) for i in range(n // 2) for d in range(2)] if PAIR else [v]
            lane_g = (r16 * i32(I) + q4 * i32(4)) * i32(2)
            if HK:
                lane_g = r16 * i32(64) + q4 * i32(8)
            if nme == 1:  # padding rows of a one-block tile: no h (the D sweeps do not load them either)
                lane_g = real[0].select(lane_g, i32(OOB))
            for idx, nb in enumerate(nbs):
                for mi in range(nme):
                    gv, uv = fx.Vector(acc[(2 * idx) * nme + mi]), fx.Vector(acc[(2 * idx + 1) * nme + mi])
                    hs = act_mul([gv[i] for i in range(4)], [uv[i] for i in range(4)])
                    pk = fx.Vector.from_elements([pack_bf16x2(hs[0], hs[1]), pack_bf16x2(hs[2], hs[3])], fx.Int32)
                    soff, uok = ((p * i32(4) + nb) * i32(16) + i32(mi * 16 * I)) * i32(2), unit_ok(2 * idx, (p, pend, v) if XP else None)
                    if HK:  # K32-major h scratch: the 16 rows x 32 B of a neuron block = one half of the 64 B records of a KiB
                        k32, par = (p * i32(2) + v + i32(4 * (idx // 2)), i32(32 * (idx % 2))) if PAIR else (p * i32(2) + (v >> i32(1)), (v & i32(1)) * i32(32))
                        soff = k32 * i32(HG) + par + i32(mi * 1024)
                    bst(pk, ro, lane_g, 0, soff if uok is None else uok.select(soff, i32(OOB)))
                    if (idx * nme + mi) % 8 == 7:
                        rocdl.sched_barrier(0)  # at most 8 activations interleaved: bounds the live VGPRs

        # The boundary between two K steps.  MXFP4 (a K step is a chunk): in front of the last sub-step, so that
        # everything the next step needs is read in the shadow of this step's last MFMAs:
        #   behind slot TW: s_waitcnt vmcnt(OPS): all but this step's own loads have arrived, i.e. K step c + 1
        #   and my quarter of chunk xi + 1 (issued behind the boundary of step c - 1); then the barrier (every
        #   wavefront has read chunk xi and staged its quarter of chunk xi + 1) and my quarter of chunk xi + 2
        #   into the buffer of chunk xi; behind the last MFMAs of fragment f: its weights of step c + 1 (into the
        #   registers the fragment just freed); behind the last but one slot: the scales and the operand of
        #   sub-step 0.
        # bf16 weights (a chunk is 4 K steps, one MFMA group per fragment): at the end of the step / chunk.
        TW = NSLOT - NF - 1
        NAF = nme if EARLY else 0  # operand registers carried into the next step
        SPREAD_ST = EARLY and not KSP and "st" in SHD
        SPREAD_RD = EARLY and not KSP and not PR and "rd" in SHD
        # the reads one slot earlier: where a slot is too short to cover the latency of a read (fewer than 4 MFMAs);
        # measured at 8 MFMAs per slot, first system: 4,096 balanced tokens 0.7 % SLOWER than in the slot before the use
        SPREAD_RE = SPREAD_RD and ("re" in SHD or nme < 4)
        SPREAD_SC = EARLY and not KSP and not PR and nme >= 2 and "sc" in SHD  # (one MFMA per slot: no MFMA follows another)
        SKK = bool(EARLY and WSK and "k" in WSK[2])  # debug build (wskew): site k, the end of every K step of an MXFP4 sweep
        # cfg.shadow "u2": the INTERIOR of a pass as its own loop over PAIRS of K steps (LA = LAX = 2).
        # An interior step is one whose loads (K step c + LA, chunk xi + LAX) lie inside the same pass and in whole
        # chunks of the piece's K range: nothing of them is masked, wrapped to the next pass or out of range.  Over a
        # pair the rotation of the ring slots and chunk buffers is the identity (the bases are loop invariants, no
        # copies at the back edge), the parity of the K step is a constant (the scale dword of a pair is fetched,
        # read and shifted once, with constants), the loop counter is 32 bit, and the first operand and the first two
        # scale factors of a step are made by the step before it (two more loop-carried values instead of a clump in
        # front of the first MFMA).  The steps in front of an odd first step and behind the interior (the last LA, and
        # a partial last chunk) run the general K step.  The same loads, reads and MFMAs with the same
        # operands in the same order per accumulator: the outputs do not change.
        # Only sweeps of up to 12 fragments per wavefront (every sweep of the 128-row build has at most 8; the 6-unit gate /
        # up pass of the 64-row build 12).  With 14 (the down sweep of the 64-row build, which stands at 492 VGPRs
        # without it) or 16 fragments the two loop bodies cost the build VGPR spills (2 of the long-lived per-lane
        # vectors of a piece in scratch memory: measured); such a sweep keeps the general K step.
        S1 = bool(SPREAD_SC and SPREAD_ST and SPREAD_RD and "u2" in SHD and GSP == 1 and LA == 2 and LAX == 2 and not umask and not ZAP and "zapb" not in XDBG and NF <= 12)
        S1BW = S1 and "bw" in SHD and nme >= 4  # the last sub-step's operand reads one slot earlier (the wait in front of the barrier)
        S1SP = S1 and "sp" in SHD and nme >= 8  # a stage load's wait, the load and the ring read of its slot in three shadows
        S1FL = S1 and "fl" in SHD and nme >= 4  # the first stage load behind the first MFMA behind the barrier
        S1LW = S1 and "lw" in SHD  # the wait for the read-ahead behind the first MFMA of the next step instead of in front of it
        # cfg.g1x: the interior K steps of the deep one-unit sweep of the gated chain, four per
        # loop iteration (LA = LAX = 4: the ring slots and chunk buffers of step c + 4 are those of step c)
        G1X = bool(cfg.g1x and nlg and NLA == 4 and kind == "g" and n == 1 and nme == 1 and EARLY and XP and GSP == 1 and NSO == 1 and not PAIR
                   and not SPREAD_SC and not S1 and not ZAP and "zapb" not in XDBG)
        assert not G1X or (LA == 4 and LAX == 4 and not QP and NF == 2 and NS == 2)

        def halves(r, lane):  # "dp": h of row 0 (read by every lane) -> MFMA row 0 for the lower K half, row 1 for the upper
            q4, r16 = lane // i32(16), lane % i32(16)
            m = (((r16 == i32(0)) & (q4 < i32(2))) | ((r16 == i32(1)) & (q4 >= i32(2)))).select(i32(-1), i32(0))
            r = fx.Vector(r)
            return [fx.Vector.from_elements([fx.Int32(r[i]) & m for i in range(4)], fx.Int32).bitcast(fx.BFloat16)]

        def read_af(vx):  # operand of sub-step 0 of the chunk in buffer vx, as loaded
            return [lds_ld(vx, mi * 4096, v4i(), 16) for mi in range(nme)]

        def step_loads_g1(j, inv, pin, sw, sx, rowv, ra, rw, rs):
            """cfg.g1x: step_loads for INTERIOR K step c + j of a one-unit sweep (c: the loop counter, the first K step of
            the iteration; j: a constant) -> ({slot: thunks}, stage thunks).  The loads of step_loads for such a step, in
            the same order and slots: the weights of K step c + j + LA, the scale dwords of K steps c + j + LA, + 1 in an
            even step (an odd step: the same out-of-range load, so that every wait count of the general K step holds
            across the loop's entry and exit), my quarter of chunk c + j + LAX: nothing masked, at offsets that are a loop
            invariant plus the counter (pin: as pair_s1) plus a constant."""
            wb = lambda f: inv["wb0"] + pin("t10", lambda c_: c_ << i32(10)) + i32((j + blk_delta(f) * STEPS) * 1024)  # noqa: E731
            wl = [lambda f=f: dma(rw, sw + i32(f * 1024), inv["vo"], wb(f), 16, AUXW, su=True) for f in range(NF)]
            if j % 2 == 0:
                wl.append(lambda: dma(rs, sw + i32(SCO), inv["sv"][0], pin("sco", lambda c_: (c_ + i32(LA)) * i32(128)) + i32(j * 128), 16, AUXW, su=True))
            else:
                wl.append(lambda: dma(rs, sw + i32(SCO), i32(OOB), 0, 16, AUXW))
            st = [lambda: dma(ra, sx, rowv[0][0], inv["sb0"] + pin("t8", lambda c_: c_ << i32(8)) + i32(j * 256 + rowv[0][1]), 16, AUXH, su=True)]
            ops = {}
            for k, ld in enumerate(wl):  # (step_loads, EARLY: spread evenly over the slots up to the step boundary)
                ops.setdefault(k * (TW + 1) // len(wl), []).append(ld)
            return ops, st

        def chunk_steps(xi, acc, ring, af, vw, vx, sw, sx, k0, k1, rowv, ra, rw, rs, lane, v, blks, sgrp, fsc, p, pend, pi, L, g1=None):
            """The GSP K steps of chunk xi -> the loop state for chunk xi + 1.  g1 (cfg.g1x): (j, inv, pin): INTERIOR K step
            xi = counter + j of a one-unit sweep (quad_g1): its parity j % 2 is a constant."""
            for s in range(GSP):
                c = xi * i32(GSP) + i32(s)
                pc = None
                if g1 is not None:
                    ops, st = step_loads_g1(g1[0], g1[1], g1[2], sw[0], sx[0], rowv, ra, rw, rs)
                elif SPREAD_SC:
                    pc, ops, st = step_loads_sc(xi, c, sw[0], sx[0], k0, k1, rowv, ra, rw, rs, lane, v, blks, sgrp, p, pend)
                else:
                    ops, st = step_loads(xi, c, s, sw[0], sx[0 if EARLY else LAX - 1], k0, k1, rowv, ra, rw, rs, lane, v, blks, sgrp, p, pend)
                # scale dwords -> this K step's two bytes (and, for an unpaired block, its own parity)
                shift = ((c & i32(1)) if SPREAD_SC else (c % i32(2))) * i32(16) + (((lane // i32(16)) >> i32(1)) * i32(8) if PR else i32(0) if PAIR else (v & i32(1)) * i32(8))
                if g1 is not None:  # (not PAIR: the wavefront's own block parity)
                    shift = i32(g1[0] % 2 * 16) + (v & i32(1)) * i32(8)
                sh = [] if SPREAD_SC else [fx.Int32(ring[NF + q]).shrui(shift) for q in range(NS)]
                wsf = [] if SPREAD_SC else [(ring[f], sh[fsc[f][0]] if FP4 else None, fsc[f][1]) for f in range(NF)]
                if SPREAD_SC:  # the shifted scale dword of a group where its first fragment needs it
                    shm = {}
                    wsf = [(ring[f], (lambda q=fsc[f][0]: shm[q] if q in shm else shm.setdefault(q, fx.Int32(ring[NF + q]).shrui(shift))), fsc[f][1]) for f in range(NF)]
                nxt = {}
                if EARLY:

                    def sync():
                        # K step c + 1 and chunk xi + 1 are in.  In the first step of a pass behind another one they
                        # were issued in front of that pass's stores: those may still be in flight (waiting for
                        # them here cost a store round trip per pass: 10 microseconds of a 1-unit piece, first system)
                        rocdl.s_waitcnt(vmcnt=(LA - 1) * OPS + (LAX - 2) * SN)
                        wait_lgkm0()  # my reads of chunk xi are done before anybody may overwrite it
                        if not KSP:  # ("gk": nobody else reads or writes my buffers)
                            bar("s")
                        for _ in range(PAD):  # debug build (cfg.pad): idle ticks at a known dose, no MFMA in flight
                            rocdl.s_nop(0)
                        if "zapb" in XDBG and NF < NFC:
                            # calibration of the zap build: the same load of zeros IN FRONT of the read of the fragment
                            # (NF MFMA slots earlier): the fragment must then be read as zeros, y wrong in every launch
                            lastb = (xi + i32(1)) >= (k1 + i32(3)) // i32(4)
                            dma(rw, sw[1 % LA] + lastb.select(i32(NF * 1024), i32((NF - 1) * 1024)), i32(OOB), 0, 16, AUXW)

                    def tail(vs=None if g1 is not None and g1[0] % 2 == 0 else svec(sw[1 % LA], lane, k0), vxn=vx[1]):
                        for q in range(NS):  # (g1, an even step: the odd step behind it keeps this pair's scale dwords)
                            nxt[NF + q] = ring[NF + q] if vs is None else lds_ld(vs, SCO + q * 256)
                        if SPREAD_RD and (nme >= 4 or "re" in SHD):  # one read behind each MFMA of the last slot ("re": two behind each of the first)
                            nxt["af"] = []
                            for mi in range(nme):
                                rd = lambda mi=mi: nxt["af"].append(lds_ld(vxn, mi * 4096, v4i(), 16))
                                pos = mi // 2 if SPREAD_RE else mi
                                ops.setdefault((NSLOT - 1, pos) if pos < nq - 1 else NSLOT - 1, []).insert(0 if pos >= nq - 1 else len(ops.get((NSLOT - 1, pos), [])), rd)
                            return
                        nxt["af"] = read_af(vxn)

                    nq = 1 if PR else nme  # MFMAs of a slot
                    if SPREAD_ST and len(st) > 1:
                        # stage load i behind MFMA i * (NF nq / len) counted from the barrier, an explicit wait
                        # in front of it (the read-ahead of the fragments runs in the same slots)
                        ops[TW] = ops.get(TW, []) + [sync, st[0]]
                        for i_ in range(1, len(st)):
                            kq = i_ * NF * nq // len(st)
                            key = TW + kq // nq if kq % nq == 0 else (TW + 1 + kq // nq, kq % nq - 1)
                            ops.setdefault(key, []).extend([wait_lgkm0, st[i_]])
                    else:
                        ops[TW] = ops.get(TW, []) + [sync] + st
                    for f in range(NF):
                        ops.setdefault(TW + 1 + f, []).append(lambda f=f, vwn=vw[1 % LA]: nxt.__setitem__(f, lds_ld(vwn, f * 1024, v4i(), 16)))
                    ops.setdefault(NSLOT - 2, []).append(tail)
                    sel = {}
                    if SPREAD_SC and nq >= 4:
                        # the scale words of the next step are merged (an odd step keeps those of the even one before
                        # it) behind MFMAs of the last slot instead of behind the step
                        for q in range(NS):
                            ops.setdefault((NSLOT - 1, min(nq - 2, (nme + 1) // 2 + q // 2)), []).append(
                                lambda q=q: sel.__setitem__(q, (((c + i32(1)) & i32(1)) == i32(0)).select(fx.Int32(nxt[NF + q]), fx.Int32(ring[NF + q]))))
                # operand of sub-step j: FP4: K32 group q4, 8-wide slice j; bf16: group s, slice q4
                if PR:
                    acc = kstep(acc, wsf, halves(af[0], lane), lambda j: halves(lds_ld(vx[0], j * 256, v4i(), 16), lane), ops)
                else:
                    acc = kstep(acc, wsf, af, lambda j: [_bf16x8(lds_ld(vx[0], mi * 4096 + (j * 256 if FP4 else s * 1024), v4i(), 16)) for mi in range(nme)], ops,
                                (lambda j, mi: _bf16x8(lds_ld(vx[0], mi * 4096 + j * 256, v4i(), 16))) if SPREAD_RD else None, pc, SPREAD_RE)
                    if pc:
                        pc.need()
                if EARLY:
                    if SKK:
                        _skew(v * i32(64))
                    if LSYNC:
                        # cfg.lds_sync: the read-ahead (ring slot of K step c + 1, its scale words, the operand of its
                        # sub-step 0) is complete before the next step issues its first load: that load refills the
                        # slot just read.  (Without it only the compiler's wait in front of the first use of fragment 0
                        # stands between the two; the reads of the last fragment and of the operand are still in
                        # flight when the load of fragment 0 is issued.)
                        wait_lgkm0()
                    if ZAP and NF < NFC:
                        # Debug build: the worst placement a compiler could choose, emulated.  An asynchronous load of
                        # zeros (out of range: it writes at once) into the fragment that was read LAST, straight behind
                        # the reads.  With lds_sync it changes nothing (the read is complete; the real refill of the
                        # fragment arrives later, loads complete in issue order).  Without it the read races with the
                        # load.  Not in the last step of a pass (the next pass reads the slot again): then into the
                        # first unused fragment of the slot (hence only the sweeps that leave one: NF < NFC).
                        last = (xi + i32(1)) >= (k1 + i32(3)) // i32(4)
                        dma(rw, sw[1 % LA] + last.select(i32(NF * 1024), i32((NF - 1) * 1024)), i32(OOB), 0, 16, AUXW)
                if not EARLY:
                    rocdl.s_waitcnt(vmcnt=0 if "w0" in XDBG else NW)  # the next K step (and my quarter of the next chunk) has arrived
                    if "lg" in XDBG:
                        wait_lgkm0()
                        for _ in range(8):
                            rocdl.s_nop(15)
                    nxt = dict(enumerate(take(vw[1 % LA], sw[1 % LA], lane, k0)))
                    if RSYNC:
                        # cfg.ring_sync: the slot just read is refilled by the asynchronous loads of the next K step
                        # (zeros at once when those are out of range: the end of a pass, K outside the piece).  The
                        # compiler schedules that load in front of its own lgkmcnt wait for these reads, and a read that
                        # is still in flight returns what the load wrote.  The reads are complete before any such load.
                        wait_lgkm0()
                # an odd K step keeps the scale dwords of the even one before it
                even = ((c + i32(1)) % i32(2)) == i32(0)
                if g1 is not None:  # the parity is a constant: nxt holds the dwords read (odd step) or kept (even step)
                    ring = [nxt[f] for f in range(NF + NS)]
                else:
                    ring = [nxt[f] for f in range(NF)] + [sel[q] if EARLY and q in sel else even.select(fx.Int32(nxt[NF + q]), fx.Int32(ring[NF + q])) for q in range(NS)]
                vw, sw = vw[1:] + vw[:1], sw[1:] + sw[:1]
                af = nxt.get("af", [])
            if not EARLY:
                wait_lgkm0()
                bar("s")  # all four wavefronts are done with this chunk
            return acc, ring, af, vw, vx[1:] + vx[:1], sw, sx[1:] + sx[:1]

        # ---- cfg.shadow "u2": the interior K steps of a pass, in pairs (see S1 above)
        def blk_delta(f):
            """16-row block of W behind fragment f minus that behind fragment 0: a constant (see `blocks`)."""
            if not GK:
                return f  # D: column blocks cb0 + f
            if PAIR:  # f = (i * 2 + d) * 2 + gu: neuron block 2 v + 8 i + d of gate (gu = 0) / up (gu = 1)
                return (f % 2) * (I // 16) + 8 * (f // 4) + (f // 2) % 2
            return f * (I // 16)  # one neuron block: gate, up

        def s1_shift(dw, sp, v):
            """A scale dword -> the bytes of a K step of parity sp (a constant), as chunk_steps shifts them."""
            if PAIR:
                return fx.Int32(dw).shrui(i32(16)) if sp else fx.Int32(dw)
            return fx.Int32(dw).shrui(i32(sp * 16) + (v & i32(1)) * i32(8))

        def s1_inv(blks, sgrp, lane, v):
            """What the loads of every interior step of a pass share (loop invariants)."""
            q4, l16 = lane // i32(16), lane % i32(16)

            def svf(o):  # per lane: where scale group q4 of scale load o lies (step_loads_sc f_v, f_w with nothing masked)
                grp = sgrp[o * 4]
                for q in range(1, min(4, NS - o * 4)):
                    grp = (q4 == i32(q)).select(sgrp[o * 4 + q], grp)
                return (q4 < i32(NS - o * 4)).select(grp * i32(SCK * 256) + l16 * i32(16), i32(OOB))

            # One scale load (up to 8 fragments): its per-lane offsets are a loop invariant (a register through the loop).
            # Two (12 fragments: the 6-unit pass of the 64-row build): made in the even step that issues the loads.
            sv = [svf(0)] if NSO == 1 else None
            return dict(wb0=(blks[0] * i32(STEPS) + i32(LA)) * i32(1024), sb0=(i32(LAX * 4) + v) * i32(64), sv=sv, svf=svf, vo=lane * i32(16))

        def s1_pre(ring, fsc, v):
            """The operand of slot 0 and the scale factors of fragments 0 and 1 of an EVEN K step whose ring slot is in
            `ring`: what kstep makes in front of slot 0, here once in front of the loop -> the loop-carried [cur, sc0, sc1]."""
            sc = [scale_of(s1_shift(ring[NF + fsc[f][0]], 0, v), fsc[f][1]) for f in range(2)]
            th, build = parts(ring[0], None, fsc[0][1], 0, sc[0])
            return [build([t() for t in th]), sc[0], sc[1]]

        def step_loads_s1(c, par, pin, sw, sx, rowv, ra, rw, rs, inv, extra=()):
            """The loads issued during INTERIOR K step c of parity par (a constant) -> (pacer, {key: item number},
            {slot: thunks}, stage thunks, loads issued in front of the K-step boundary).  The loads of step_loads_sc
            for such a step, in the same order and slots: the weights of K step c + LA and my quarter of chunk c + LAX,
            nothing masked, at offsets that are a loop invariant plus the counter; the scale dwords of K steps c + LA,
            c + LA + 1 in an even step.  An odd step issues no scale load (step_loads_sc issues one that is out of
            range).  c: the EVEN K step of the pair (the loop counter); pin(key, f): a value f(counter) of the pair,
            made once from a copy of the counter that the optimizer cannot look through (see pair_s1).  extra: more
            items (earliest slot, thunk, key) for the pacer.  The items are emitted in the order of their earliest
            slots; every value is made where it is first asked for, so the order of the items only places instructions,
            it cannot change a value."""
            X = {}
            S0 = min(4, (TW + 1) // 3)
            wslot = [S0 + k * (TW + 1 - S0) // OPS for k in range(OPS)]  # slots of the ring loads (as step_loads_sc)
            if NF >= 4:  # ... but not the last slot of a sub-step: its MFMAs carry the operand reads of the next one
                wslot = [t_ - 1 if t_ % NF == NF - 1 and t_ - 1 not in wslot else t_ for t_ in wslot]
            nq = nme

            def val(key, fn):
                if key not in X:
                    X[key] = fn()
                return X[key]

            # ((first block) STEPS + c + par + LA) 1024, ((c + par + LAX) * 4 + v) * 64 and, in an even step, ((c + LA) >> 1) * 256
            wb = lambda: val("wb", lambda: inv["wb0"] + pin("t10", lambda c_: c_ << i32(10)) + i32(par * 1024) if par else inv["wb0"] + pin("t10", lambda c_: c_ << i32(10)))  # noqa: E731
            woff = lambda f: val(("wo", f), lambda: wb() + i32(blk_delta(f) * STEPS * 1024) if f else wb())  # noqa: E731
            sco = lambda: pin("sco", lambda c_: (c_ + i32(LA)) * i32(128))  # noqa: E731
            sb = lambda: val("sb", lambda: inv["sb0"] + pin("t8", lambda c_: c_ << i32(8)) + i32(par * 256) if par else inv["sb0"] + pin("t8", lambda c_: c_ << i32(8)))  # noqa: E731
            soff = lambda mi: val(("so", rowv[mi][1]), lambda: sb() + i32(rowv[mi][1]) if rowv[mi][1] else sb())  # noqa: E731
            sv = lambda o: inv["sv"][o] if inv["sv"] is not None else val(("sv", o), lambda: inv["svf"](o))  # noqa: E731
            items = [(wslot[0] - 2, wb, "wb")] + [(wslot[f] - 1, (lambda f=f: woff(f)), ("w", f)) for f in range(NF)]
            if par == 0:
                items.append((wslot[NF] - 1, sco, "sco"))
                if inv["sv"] is None:
                    items += [(wslot[NF + o] - 2, (lambda o=o: sv(o)), ("sv", o)) for o in range(NSO)]
            items.append((TW - 1, sb, "sb"))
            items += [(TW + (mi * NF * nq // nme) // nq, (lambda mi=mi: soff(mi)), ("x", mi)) for mi in range(nme)]
            items += list(extra)
            pc, num = Pacer(), {}
            for slot, fn, key in sorted(items, key=lambda it: it[0]):  # (stable: equal slots keep the order above)
                num[key] = pc.add(fn, slot)

            def wload(f):
                pc.need(num["w", f])
                dma(rw, sw + i32(f * 1024), inv["vo"], woff(f), 16, AUXW, su=True)

            def scales(o):
                pc.need(num["sco"])
                dma(rs, sw + i32(SCO + o * 1024), sv(o), sco(), 16, AUXW, su=True)

            def stg(mi):
                pc.need(num["x", mi])
                dma(ra, sx + i32(mi * 4096), rowv[mi][0], soff(mi), 16, AUXH, su=True)

            wl = [lambda f=f: wload(f) for f in range(NF)] + ([lambda o=o: scales(o) for o in range(NSO)] if par == 0 else [])
            ops = {}
            for k, ld in enumerate(wl):
                ops.setdefault(wslot[k], []).append(ld)
            return pc, num, ops, [lambda mi=mi: stg(mi) for mi in range(nme)], len(wl)

        def step_s1(c, par, pin, acc, ring, af, pre, vw, vx, sw, sx, k0, rowv, ra, rw, rs, lane, v, inv, fsc):
            """INTERIOR K step c + par of parity par (a constant; c: the even step of the pair): chunk_steps for such a
            step.  vw, vx, sw, sx: the ring slots and chunk buffers of this step [0] and the next [1] (loop
            invariants: the caller swaps them per step).  -> (acc, ring, af, pre) of the K step behind it."""
            nq = nme
            shm, nxt, P = {}, {}, {}
            # the first two scale factors of K step c + 1 (its dwords: this pair's in an even step, else those read behind the boundary)
            dwn = (lambda q: ring[NF + q]) if par == 0 else (lambda q: nxt[NF + q])
            scn = lambda f: P[f] if f in P else P.setdefault(f, scale_of(s1_shift(dwn(fsc[f][0]), 1 - par, v), fsc[f][1]))  # noqa: E731
            pc, num, ops, st, nown = step_loads_s1(c, par, pin, sw[0], sx[0], rowv, ra, rw, rs, inv, [(TW + (3 if NF >= 4 else 2), (lambda f=f: scn(f)), ("sc", f)) for f in range(2)])
            wsf = [(ring[f], (lambda q=fsc[f][0]: shm[q] if q in shm else shm.setdefault(q, s1_shift(ring[NF + q], par, v))), fsc[f][1]) for f in range(NF)]
            free = [m for m in range(nq - 1) if m % 2 == 0] or [0]  # MFMAs of a slot that are followed by an MFMA, not by an upconvert (4 row blocks or more)

            def sync():
                # K step c + 1 and chunk c + 1 are in: all but the loads this step issued in front of here (see chunk_steps)
                rocdl.s_waitcnt(vmcnt=nown)
                wait_lgkm0()  # my reads of chunk c are done before anybody may overwrite it
                bar("s")
                for _ in range(PAD):  # debug build (cfg.pad)
                    rocdl.s_nop(0)

            def tail(vxn=vx[1]):  # the operand of sub-step 0 of chunk c + 1 (chunk_steps: tail, without the scale words)
                if nme >= 4 or "re" in SHD:
                    nxt["af"] = []
                    for mi in range(nme):
                        rd = lambda mi=mi: nxt["af"].append(lds_ld(vxn, mi * 4096, v4i(), 16))
                        pos = mi // 2 if SPREAD_RE else mi
                        ops.setdefault((NSLOT - 1, pos) if pos < nq - 1 else NSLOT - 1, []).insert(0 if pos >= nq - 1 else len(ops.get((NSLOT - 1, pos), [])), rd)
                    return
                nxt["af"] = read_af(vxn)

            if S1LW:
                # the read-ahead of the step before is complete before this step's first load into LDS (the end of slot
                # wslot[0] >= S0).  At the end of that step the wait stalls 36 - 56 ticks behind its last two reads
                # (measured); two slots in front of the first load the reads are 8 or more MFMAs old.
                s0 = min(4, (TW + 1) // 3)
                ops.setdefault((max(0, s0 - 2), min(nq - 2, 3) if s0 < 3 else 0), []).append(wait_lgkm0)
            # the K-step boundary and my quarter of chunk c + LAX (chunk_steps, SPREAD_ST)
            if S1FL:
                ops[TW] = ops.get(TW, []) + [sync]
                ops.setdefault((TW + 1, free[0]), []).append(st[0])
            else:
                ops[TW] = ops.get(TW, []) + [sync, st[0]]
            for i_ in range(1, len(st)):
                kq = i_ * NF * nq // len(st)
                if S1SP and kq % nq == 0 and TW + kq // nq < NSLOT - 1:
                    # at the end of slot TW + kq / nq in chunk_steps (wait, M0, load, ring read between two MFMAs): here the
                    # wait behind one MFMA, the load behind the next, the ring read at the slot's end
                    ml = free[-1] if free[-1] >= 1 else nq - 2
                    ops.setdefault((TW + kq // nq, ml - 1), []).append(wait_lgkm0)
                    ops.setdefault((TW + kq // nq, ml), []).append(st[i_])
                    continue
                key = TW + kq // nq if kq % nq == 0 else (TW + 1 + kq // nq, kq % nq - 1)
                ops.setdefault(key, []).extend([wait_lgkm0, st[i_]])
            for f in range(NF):
                ops.setdefault(TW + 1 + f, []).append(lambda f=f, vwn=vw[1]: nxt.__setitem__(f, lds_ld(vwn, f * 1024, v4i(), 16)))
            ops.setdefault(NSLOT - 2, []).append(tail)
            if par == 1:
                # the scale dwords of the next pair (K steps c + 1, c + 2; fetched during K step c - 1: in since the boundary)

                def rds():
                    vs = svec(sw[1], lane, k0)
                    for q in range(NS):
                        nxt[NF + q] = lds_ld(vs, SCO + q * 256)

                # (a slot behind the first stage loads where the pass has the slots: the wait of the next stage load then
                # finds them 5 or more MFMAs old; 3 MFMAs behind them it stalled 15 ticks: measured)
                ops.setdefault((TW + 2, free[0]) if NF >= 4 else (TW + 1, free[1 if S1FL and len(free) > 1 else 0]), []).append(rds)

            def post_parts():  # the upconverts of slot 0 of K step c + 1, over the MFMAs of the last slot
                pc.need(max(num["sc", 0], num["sc", 1]))
                return parts(nxt[0], None, fsc[0][1], 0, scn(0))

            post = dict(parts=post_parts)
            acc = kstep(acc, wsf, af, lambda j: [_bf16x8(lds_ld(vx[0], mi * 4096 + j * 256, v4i(), 16)) for mi in range(nme)], ops,
                        lambda j, mi: _bf16x8(lds_ld(vx[0], mi * 4096 + j * 256, v4i(), 16)), pc, SPREAD_RE,
                        pre=(pre[0], {0: pre[1], 1: pre[2]}), post=post, bw=S1BW)
            pc.need()
            if SKK:
                _skew(v * i32(64))
            if LSYNC and not S1LW:
                wait_lgkm0()  # cfg.lds_sync: the read-ahead is complete before the next step issues its first load
            ring = [nxt[f] for f in range(NF)] + [ring[NF + q] if par == 0 else nxt[NF + q] for q in range(NS)]
            return acc, ring, nxt["af"], [post["cur"], scn(0), scn(1)]

        def pair_s1(c, acc, ring, af, pre, vw, vx, sw, sx, k0, rowv, ra, rw, rs, lane, v, inv, fsc):
            """Two interior K steps, c (even) and c + 1 -> the loop state for K step c + 2.  After two steps the ring
            slots and chunk buffers are those of step c again: nothing rotates in registers."""
            # What the loads take from the counter (c << 10, c << 8, (c + LA) * 128) goes through an identity the optimizer
            # cannot look through (a pin to "any SGPR"), made once per pair where a step first asks for it: the sum of
            # such a value and a load's constant then stays where the source computes it.  Tried instead:
            # a strict pin on the counter itself (it is carried along the counter's phi: a register copy at the top
            # and one at the back edge) and a soft pin on it (no copies, the loop strength reduction leaves the
            # counter alone, but 152 instead of 81 SGPR spill slots in the kernel for 4 ticks per pair).  With these
            # pins the strength reduction still keeps c << 10, c << 8 and (c + LA) * 128 as three more induction
            # variables, added up at the back edge (12 ticks per pair, measured).
            cs = {}
            pin = lambda key, fn: cs[key] if key in cs else cs.setdefault(key, fx.Int32(sched_sgpr(raw(fn(c)))))  # noqa: E731
            for par in range(2):
                acc, ring, af, pre = step_s1(c, par, pin, acc, ring, af, pre, vw, vx, sw, sx, k0, rowv, ra, rw, rs, lane, v, inv, fsc)
                vw, vx, sw, sx = vw[1:] + vw[:1], vx[1:] + vx[:1], sw[1:] + sw[:1], sx[1:] + sx[:1]
            # The carried scale factors, the same way: a factor that is only used in the next iteration is otherwise
            # computed again at the loop top from the carried scale dword (phi of f(x) -> f(phi of x)): two vector
            # instructions in front of the first MFMA.
            return acc, ring, af, [pre[0], sched_vgpr(raw(pre[1])), sched_vgpr(raw(pre[2]))]

        def quad_g1(c, acc, ring, af, vw, vx, sw, sx, k0, k1, rowv, ra, rw, rs, lane, v, blks, sgrp, fsc, p, pend, pi, L, inv):
            """cfg.g1x: four interior K steps, c (even) .. c + 3, of a one-unit sweep -> the loop state for K step c + 4.
            After four steps the ring slots and chunk buffers are those of step c again (LA = LAX = 4): nothing rotates
            in registers.  What the loads take from the counter is pinned once per iteration (see pair_s1)."""
            cs = {}
            pin = lambda key, fn: cs[key] if key in cs else cs.setdefault(key, fx.Int32(sched_sgpr(raw(fn(c)))))  # noqa: E731
            for j in range(4):
                acc, ring, af, vw, vx, sw, sx = chunk_steps(c + i32(j), acc, ring, af, vw, vx, sw, sx, k0, k1, rowv, ra, rw, rs, lane, v, blks, sgrp, fsc, p, pend, pi, L, g1=(j, inv, pin))
            return acc, ring, af

        @flyc.jit
        def enter(L, tid, p, pend, k0, k1, rows, ra, rw, rs):
            """The first loads of pass p when no pass before it issued them (pend: the chain of passes ends there)."""
            prologue(L, p, k0, k1, None, rows, ra, rw, rs, tid % i32(64), uni(tid // i32(64)), pend)
            rocdl.s_waitcnt(vmcnt=(LA - 1) * (OPS + (SN if XP else 0)))  # the first K step: only the LA - 1 later ones are behind it

        @flyc.jit
        def sweep(L, tid, p, pi, pend, go, k0, k1, rows, real, ra, rw, rs, ro, fr=None, pre=None):
            """Pass p (the pi-th of its chain, which ends at pend) over K32 groups [k0, k1) of the operand rows
            (rows[mi]: per lane, the row of block mi in ra).  go: a pass follows (its first loads are issued here).
            fr (cfg.frontier, D sweeps): (flags, pcap, epoch, -, the piece's slab index, direct): the progress store."""
            lane = tid % i32(64)
            v = uni(tid // i32(64))  # wavefront
            r16, q4 = lane % i32(16), lane // i32(16)
            zero = fx.Vector.filled(4, 0.0, fx.Float32)
            if const_expr(ZREG):
                # A zero the compiler cannot fold to a constant, in a scalar register: bits 4 and up of the 4-bit XCC_ID
                # field.  (`sched_sgpr(0)`, a pinned constant, gave the same registers at heights 64 / 128 and a kernel
                # that faults at height 16 with the f16 slab, direct plan.  The pin is not the cause: that register
                # assignment met an LLVM miscompile (llvm/llvm-project#225054, see cfg.arg_gap).  cfg.zpin rebuilds it.)
                zf = xcc_id().shrui(i32(4)).bitcast(fx.Float32)
                if const_expr(cfg.zpin):  # debug build: the strictly pinned constant described above
                    from flydsl.expr.rocdl.experimental import sched_sgpr

                    zf = fx.Int32(sched_sgpr(raw(i32(0)))).bitcast(fx.Float32)
                zero = fx.Vector.from_elements([zf] * 4, fx.Float32)
            blks, sgrp, fsc = blocks(p, v)
            x0, x1 = k0 // i32(4), (k1 + i32(3)) // i32(4)  # 128-wide chunks of K
            rowv = row_offsets(rows, lane)
            if const_expr(XP):  # the ring and the chunk buffers rotate on over the pass boundaries: this pass starts at step pi * S
                lin0 = pi * (x1 - x0)
                sw0 = [L + i32(WOFF) + ((lin0 * i32(GSP) + i32(k)) % i32(LA)) * i32(4 * SLOT) + v * i32(SLOT) for k in range(LA)]
                sx0 = [L + ((lin0 + i32(k)) % i32(LAX)) * i32(XB) + v * i32(1024) for k in range(LAX)]
                qx = (k0 % i32(4)) + (q4 & i32(1)) if PR else q4  # "dp": the K32 groups of the piece, twice
                vx0 = [sx0[k] - v * i32(1024) + (qx * i32(1024 if FP4 else 256) + (i32(0) if PR else r16 * i32(16))) for k in range(LAX)]
                if const_expr(KSP):  # my own buffers (one pass per chain: pi = 0)
                    sx0 = [buf0(L, k, v) for k in range(LAX)]
                    vx0 = [sx0[k] + q4 * i32(1024) + r16 * i32(16) for k in range(LAX)]
            else:
                sw0 = [slot0(L, k, v) for k in range(LA)]  # ring slots of this and the next K steps: scalar, per lane
                sx0 = [buf0(L, k, v) for k in range(LAX)]  # chunk buffers: where I stage, where a lane reads
                vx0 = [L + i32(k * XB) + (q4 * i32(1024 if FP4 else 256) + r16 * i32(16)) for k in range(LAX)]
            vw0 = [sw0[k] + lane * i32(16) for k in range(LA)]

            # behind the first K step's loads: LA - 1 steps and, after a pass, its stores
            # (The rows a few ulp off that bf16 builds gave next to another process's kernels, status 0, were not this
            # count: dropping NST from it for the sweeps whose first loads are issued right in front of the stores did
            # not remove them.  The cause was the read / load race that cfg.ring_sync closes.)
            rocdl.s_waitcnt(vmcnt=min(63, (LA - 1) * OPS + ((LAX - 1) * SN if XP else 0) + NST))
            first = take(vw0[0], sw0[0], lane, k0)
            wait_lgkm0()
            if const_expr(not KSP):
                bar("s")  # ... and every wavefront's quarter of the first chunk is in LDS
            af0 = read_af(vx0[0]) if EARLY else []
            if const_expr(EARLY and LSYNC):
                wait_lgkm0()  # cfg.lds_sync: only the operand of sub-steps 1 .. 3 is in flight when a load is issued
            if const_expr(SKK):
                _skew(tid)
            # QP: K in four quarters, each summed from zero, the partial sums added in the order 0, 1, 2, 3: the bits of
            # the K-split pass, so that h does not depend on which pass (hence which grid) computes a neuron.
            state, part, xs = [zero] * NA + first + af0 + vw0 + vx0 + sw0 + sx0, None, x0
            if const_expr(S1):
                # cfg.shadow "u2": the interior K steps in pairs, [x0, xbp): only from an even x0 (the parity of a K step
                # is a constant in the pair), every load of them in whole chunks of this pass (K step c + LA < k1 // 4)
                xf = k1 // i32(4)
                xbp = x0 + (((x0 & i32(1)) == i32(0)) & ((xf - i32(LA)) > x0)).select((xf - i32(LA) - x0) // i32(2), i32(0)) * i32(2)
                inv = s1_inv(blks, sgrp, lane, v)
                a_s, r_s, f_s, p_s = [zero] * NA, first, af0, s1_pre(first, fsc, v)
                for xi_ in range(x0, xbp, i32(2)):
                    a_s, r_s, f_s, p_s = pair_s1(i32(xi_), a_s, r_s, f_s, p_s, vw0, vx0, sw0, sx0, k0, rowv, ra, rw, rs, lane, v, inv, fsc)
                if const_expr(S1LW and LSYNC):
                    wait_lgkm0()  # the read-ahead of the last pair (each step of a pair waits for that of the step before it)
                state, xs = list(a_s) + list(r_s) + list(f_s) + vw0 + vx0 + sw0 + sx0, xbp
            if const_expr(G1X):
                # cfg.g1x: the interior K steps four per iteration, [x0, xbq): only from an even x0 (the parity of a K step
                # is a constant in the iteration), every load of them in whole chunks of this pass (K step c + LA < k1 // 4)
                xg = k1 // i32(4)
                xbq = x0 + (((x0 & i32(1)) == i32(0)) & ((xg - i32(LA)) > x0)).select((xg - i32(LA) - x0) // i32(4), i32(0)) * i32(4)
                ginv = s1_inv(blks, sgrp, lane, v)
                a_g, r_g, f_g = [zero] * NA, first, af0
                for xi_ in range(x0, xbq, i32(4)):
                    a_g, r_g, f_g = quad_g1(i32(xi_), a_g, r_g, f_g, vw0, vx0, sw0, sx0, k0, k1, rowv, ra, rw, rs, lane, v, blks, sgrp, fsc, p, pend, pi, L, ginv)
                state, xs = list(a_g) + list(r_g) + list(f_g) + vw0 + vx0 + sw0 + sx0, xbq
            for qi in range_constexpr(4 if QP else 1):
                xa = x0 + i32(qi * QS) if QP else xs
                xb = x0 + i32((qi + 1) * QS) if QP else x1
                for xi_, stc in range(xa, xb, i32(1), init=state):
                    acc, ring, af, rest = list(stc[:NA]), list(stc[NA : NA + NR]), list(stc[NA + NR : NA + NR + NAF]), list(stc[NA + NR + NAF :])
                    vw, vx, sw, sx = rest[:LA], rest[LA : LA + LAX], rest[LA + LAX : 2 * LA + LAX], rest[2 * LA + LAX :]
                    acc, ring, af, vw, vx, sw, sx = chunk_steps(i32(xi_), acc, ring, af, vw, vx, sw, sx, k0, k1, rowv, ra, rw, rs, lane, v, blks, sgrp, fsc, p, pend, pi, L)
                    res = yield acc + ring + af + vw + vx + sw + sx
                if const_expr(QP):
                    # the running sum waits in AGPRs behind the accumulators (a copy for the first quarter)
                    nxt = []
                    for i in range_constexpr(NA):
                        nxt.append(sched_agpr(res[i] if part is None else raw(fx.Vector(part[i]) + fx.Vector(res[i])), regnum=4 * (NA + i)))
                        if i % 4 == 3:
                            rocdl.sched_barrier(0)  # at most 4 sums interleaved: bounds the live VGPRs
                    part = nxt
                    state = [zero] * NA + list(res[NA:])
            if const_expr(QP):
                res = part
            if const_expr(not XP):
                prologue(L, p + i32(n if GK else 1), k0, k1, go, rows, ra, rw, rs, lane, v)
            if const_expr(pre is not None):  # cfg.dp1: the first loads of the down chain, in front of this pass's h store
                rocdl.sched_barrier(0)
                pre()
            rocdl.sched_barrier(0)  # the wait counts assume this order: the stores behind the loads
            if const_expr(FRONT and fr is not None and FWPOS == "mid"):
                # cfg.frontier: the passes 0 .. pi - 1 of the piece are stored: every K step of THIS pass waited for all
                # but its own loads (vmcnt) and then for the K-step barrier, so the stores of the pass before have
                # returned for all four wavefronts.  The store goes in FRONT of this pass's own slab stores: published one
                # store burst earlier than behind them (the writer's time is the same in both places).
                fpub(fr, tid, fr[4], pi * i32(n))
                rocdl.sched_barrier(0)
            epilogue(list(res[:NA]), p, v, r16, q4, real, ro, L, lane, pend)
            rocdl.sched_barrier(0)

        # ---- cfg.dp1: the "dp" column passes of a piece as ONE chain.  No ring, no chunk
        #      buffer: a pass's 8 weight loads and 8 scale dwords (per lane exactly what `take` read from the ring slot)
        #      and the 4 slices of h (what `halves` read from the chunk buffer) are loads into registers, which the
        #      compiler tracks (its own s_waitcnt vmcnt in front of the first use).  LDS holds only the pack of a pass
        #      (private cells; its read is complete before the store that uses it, hence before the next pass's writes).
        DLA = 2  # column passes of look-ahead: the registers of three passes are live at most

        def gld(ty, rs, voff, soff, aux=0):
            return rocdl.raw_ptr_buffer_load(ty, rs, i32(voff), i32(soff), aux=aux)

        def dp1_vec(tid, k0):
            lane = tid % i32(64)
            q4, l16, v, c = lane // i32(16), lane % i32(16), uni(tid // i32(64)), k0 // i32(4)
            kq = (k0 % i32(4)) + (q4 & i32(1))  # the lane's K32 group of the K step (as `issue`, `svec`)
            return dict(lane=lane, q4=q4, r16=l16, v=v,
                        wv=kq * i32(256) + l16 * i32(16) + (q4 >> i32(1)) * i32(STEPS * 1024),  # weights: per lane
                        sv=(kq * i32(16) + l16) * i32(4),  # the lane's scale dword in the 256 B of a scale group
                        wb=uni(v * i32(n * STEPS * 1024) + c * i32(1024)),  # wave-uniform parts: wavefront, K step
                        sb=uni(v * i32((n // 2) * SCK * 256) + (c // i32(2)) * i32(256)),
                        shift=(c % i32(2)) * i32(16) + (q4 >> i32(1)) * i32(8))  # as chunk_steps: K step parity, block parity

        def dp1_loads(p, d, rw, rs, out):
            """The loads of column pass p (a Python int), one thunk each: fragment f = the column blocks (4 p + v) n + 2 f
            (lanes q4 < 2) and + 1 (q4 >= 2), then its scale group's dword -> out[f], out[NF + f]."""
            ths = [lambda f=f: out.__setitem__(f, gld(v4i(), rw, d["wv"], d["wb"] + i32((4 * p * n + 2 * f) * STEPS * 1024), AUXW)) for f in range(NF)]
            return ths + [lambda q=q: out.__setitem__(NF + q, gld(T.i32, rs, d["sv"], d["sb"] + i32((4 * p * (n // 2) + q) * SCK * 256), AUXW)) for q in range(NS)]

        def dp1_chain(L, tid, k0, real, ra, rw, rs, ro, rkt, d, w, ncp):
            """The ncp column passes; w[0]: the loads of pass 0 (issued in front of the gate / up pass's h store)."""
            lane, v, r16, q4 = d["lane"], d["v"], d["r16"], d["q4"]
            zero = fx.Vector.filled(4, 0.0, fx.Float32)
            if ZREG:  # as `sweep`
                zf = xcc_id().shrui(i32(4)).bitcast(fx.Float32)
                if cfg.zpin:
                    zf = fx.Int32(sched_sgpr(raw(i32(0)))).bitcast(fx.Float32)
                zero = fx.Vector.from_elements([zf] * 4, fx.Float32)
            # h of row 0: slice j (8 neurons) of the lane's K32 group, k0 + (q4 & 1): what every lane read from the chunk buffer
            hb = uni(k0 * i32(KG))
            hraw = [gld(v4i(), ra, (q4 & i32(1)) * i32(KG), hb + i32(16 * j), AUXH) for j in range(SUB)]
            for p in range(1, min(DLA, ncp)):
                w[p] = {}
                for th in dp1_loads(p, d, rw, rs, w[p]):
                    th()
            rocdl.sched_barrier(0)
            hop = [halves(hraw[j], lane) for j in range(SUB)]
            for p in range(ncp):
                ops = {}
                if p + DLA < ncp:  # the loads of pass p + DLA, one behind every second MFMA
                    w[p + DLA] = {}
                    ths = dp1_loads(p + DLA, d, rw, rs, w[p + DLA])
                    for k, th in enumerate(ths):
                        ops.setdefault(k * NSLOT // len(ths), []).append(th)
                sh = [fx.Int32(w[p][NF + q]).shrui(d["shift"]) for q in range(NS)]
                acc = kstep([zero] * NA, [(w[p][f], sh[f], 0) for f in range(NF)], None, lambda j: hop[j], ops)
                rocdl.sched_barrier(0)
                epilogue(list(acc), i32(p), v, r16, q4, real, ro, L, lane, i32(ncp))
                rocdl.sched_barrier(0)
                kpst(rkt, tid, i32(p))
                skew(tid, "s")  # debug build (wskew): the wavefronts of a workgroup out of step between two passes

        if PR and cfg.dp1:
            DP1F[nme] = (dp1_vec, dp1_loads, dp1_chain)

        # ---- cfg.dpu: the plain "d" column passes of a piece of S whole K steps (2 S units,
        #      first unit a multiple of 2 S) as ONE chain.  What a K step of `sweep` takes from the ring slot (`take`: NF
        #      weight fragments, NS scale dwords) and from the chunk buffer (the operand of its SUB sub-steps) is loaded
        #      into registers, which the compiler tracks; nothing is in LDS.  The loads of K step t = p S + s of the chain
        #      (pass p, step s): see dpu_chain; those of step 0 go out in front of the gate / up pass's h store.  The tile
        #      may have any number of real rows (the operand rows and the stores are masked per lane, as in `sweep`).
        def dpu_vec(tid, k0):
            lane = tid % i32(64)
            q4, l16, v, c0 = lane // i32(16), lane % i32(16), uni(tid // i32(64)), k0 // i32(4)
            return dict(lane=lane, q4=q4, r16=l16, v=v,
                        wv=lane * i32(16),  # weights: the lane's 16 B of a fragment's KiB (as `issue`)
                        sv=lane * i32(4),  # the lane's dword in the 256 B of a scale group (as `svec`)
                        wb=uni(v * i32(n * STEPS * 1024) + c0 * i32(1024)),  # wave-uniform parts: wavefront, first K step
                        sb=uni(v * i32((n // 2) * SCK * 256) + (c0 // i32(2)) * i32(256)),
                        par=uni(c0 % i32(2)))  # parity of the first K step (S > 1: even)

        def dpu_loads(p, s, d, rw, rs, out):
            """The loads of K step c0 + s of column pass p (Python ints), one thunk each -> (scale thunks, weight thunks).
            Weights: fragment f = the column block (4 p + v) n + f -> out[f].  Scales, in an even step (and a pass of one
            step): the dwords of its scale groups -> out[NF + q] (an odd step keeps those of the even step before it: the
            same pair of K steps)."""
            wl = [lambda f=f: out.__setitem__(f, gld(v4i(), rw, d["wv"], d["wb"] + i32(((4 * p * n + f) * STEPS + s) * 1024), AUXW)) for f in range(NF)]
            sl = []
            if s % 2 == 0:
                sl = [lambda q=q: out.__setitem__(NF + q, gld(T.i32, rs, d["sv"], d["sb"] + i32((4 * p * (n // 2) + q) * SCK * 256 + (s // 2) * 256), AUXW)) for q in range(NS)]
            return sl, wl

        def dpu_chain(L, tid, k0, S, real, ra, rw, rs, ro, rkt, d, w, ncp):
            """The ncp column passes of S K steps each; w[0]: the loads of K step 0 (issued in front of the gate / up pass's
            h store).  Where the loads of K step t = p S + s go (the scale dwords first: a step's first upconvert reads them):
              t = 1: over the first sub-step of K step 0 (fragment f behind the first MFMA of fragment f);
              t >= 2: over the LAST sub-step of K step t - 2, fragment f behind the last MFMA that reads fragment f of that
                      step (into the registers it frees): a load is a whole K step and more ahead of its first use, and the
                      registers of two K steps (and three sets of scale dwords) are live at most."""
            lane, v, r16, q4 = d["lane"], d["v"], d["r16"], d["q4"]
            zero = fx.Vector.filled(4, 0.0, fx.Float32)
            if ZREG:  # as `sweep`
                zf = xcc_id().shrui(i32(4)).bitcast(fx.Float32)
                if cfg.zpin:
                    zf = fx.Int32(sched_sgpr(raw(i32(0)))).bitcast(fx.Float32)
                zero = fx.Vector.from_elements([zf] * 4, fx.Float32)
            # h: slice j (8 neurons) of the lane's K32 group of K step s, 4 (c0 + s) + q4, of the lane's row: what a lane
            # read from the chunk buffer (`stage`: zeros for a padding row)
            hb = uni(k0 * i32(KG))
            hv = real[0].select(r16 * i32(RW) + q4 * i32(KG), i32(OOB))
            HP = S > 2  # more than two K steps per pass: h of K step t is loaded behind the first MFMA of step t - 1, in every pass

            def hload(s):
                return [gld(v4i(), ra, hv, hb + i32(4 * s * KG + 16 * j), AUXH) for j in range(SUB)]

            if HP:
                hcur = {0: hload(0)}
                rocdl.sched_barrier(0)
            else:
                hraw = [[gld(v4i(), ra, hv, hb + i32(4 * s * KG + 16 * j), AUXH) for j in range(SUB)] for s in range(S)]
                rocdl.sched_barrier(0)
                hop = [[[_bf16x8(hraw[s][j])] for j in range(SUB)] for s in range(S)]
            nt = ncp * S

            def later(t, ops, first):
                """The loads of K step t into ops: over the first (first=True) or the last sub-step of the step that issues them."""
                if t >= nt:
                    return
                w[t] = {}
                sl, wl = dpu_loads(t // S, t % S, d, rw, rs, w[t])
                base = 0 if first else NSLOT - NF
                ops.setdefault(base if first else base - 1, []).extend(sl)
                for f, th in enumerate(wl):
                    ops.setdefault(base + f, []).append(th)

            for p in range(ncp):
                acc = [zero] * NA
                for s in range(S):
                    t, ops = p * S + s, {}
                    if HP and t + 1 < nt:  # (in front of the loads of K step t + 2: loads return in issue order)
                        ops.setdefault(0, []).append(lambda t=t: hcur.__setitem__(t + 1, hload((t + 1) % S)))
                    if t == 0:
                        later(1, ops, True)
                    later(t + 2, ops, False)
                    # scale dwords -> this K step's two bytes (as chunk_steps: by the K step's parity; S > 1: that of s)
                    sh = [fx.Int32(w[t - s % 2][NF + q]) for q in range(NS)]
                    if S == 1 or s % 2:
                        sh = [x.shrui(d["par"] * i32(16) if S == 1 else i32(16)) for x in sh]
                    if HP:
                        acc = kstep(acc, [(w[t][f], sh[f // 2], f % 2) for f in range(NF)], None, lambda j, t=t: [_bf16x8(hcur[t][j])], ops)
                    else:
                        acc = kstep(acc, [(w[t][f], sh[f // 2], f % 2) for f in range(NF)], None, lambda j, s=s: hop[s][j], ops)
                    rocdl.sched_barrier(0)
                epilogue(list(acc), i32(p), v, r16, q4, real, ro, L, lane, i32(ncp))
                rocdl.sched_barrier(0)
                kpst(rkt, tid, i32(p))
                skew(tid, "s")  # debug build (wskew): the wavefronts of a workgroup out of step between two passes

        if kind == "d" and not hvis and cfg.DPU and nme == 1:
            assert FP4 and PAIR and not PR and NS == NF // 2 and NA == NF and 2 * 4 * NF + 3 * NS + 16 * min(cfg.DPU // 2, 2) <= 200  # VGPRs: two K steps, h
            DPUF[nme] = (dpu_vec, dpu_loads, dpu_chain)
        return enter, sweep

    # ---- one piece = (tile st, units [a, b)) with nme real 16-row blocks: G passes of 4, 2, 1 units (only real
    #      units), h to the scratch; then D column passes, partial -> slab
    def make_phases(nme):
        sizes = cfg.g_slots(nme)
        # MXFP4, passes of 8 / 4 / 2 / 1 units: what is left of a piece behind its full passes is ONE pass of the
        # smallest size that holds it, its surplus fragments masked (a narrow pass costs a wide one's fixed part
        # again: 12 microseconds per pass at DeepSeek-V3 decode sizes, first system), instead of the binary remainder.
        MASK = FP4 and sizes == (8, 4, 2, 1)
        gs = [make_sweep("g", ns, nme, umask=MASK) for ns in sizes]
        BORROW = 1 if sizes[0] == 6 else 0  # 6 + 2 units -> 4 + 4: no pass with a K step too short for the lookahead
        NBD = cfg.nbd(nme)
        NCP = H // (64 * NBD)
        d_enter, d_sweep = make_sweep("d", NBD, nme)
        DP = cfg.pack and nme == 1 and NBD % 2 == 0 and NBD >= 4  # (NBD = 2: one fragment, no operand carried between K steps)
        dp_enter, dp_sweep = make_sweep("dp", NBD, nme) if DP else (None, None)
        dc_enter, dc_sweep = make_sweep("d", NBD, nme, hvis=True) if CHAIN else (None, None)  # chain seams: the owner's D sweep
        # K split (ZMoeConfig.ksplit): calls with no more units than CUs (decode, M = 1: every piece of the rule's grid is
        # one unit) take the K-split pass for one-unit passes, and every other gate / up pass of the call sums K in
        # the same four quarters ("qp"), so that h has the same bits whichever pass, hence whichever grid, computes a
        # neuron.  All other calls run the plain passes.  The choice depends on the input only (units), never on g.
        # cfg.kbytes: the K-split passes of ONE and of TWO units in EVERY call; the other passes as in the default build
        # (no K quarters: see the field).  It takes the place of `ksplit` in the builds it applies to.
        KBP = cfg.KB and nme == 1 and sizes == (8, 4, 2, 1)
        KBG = KBP and cfg.KBG  # kbytes="gate": ksm carries `kb_gate` of the call; 0: the chain of the default build
        KSP = cfg.ksplit and nme == 1 and 1 in sizes[1:] and not KBP
        gsq = [make_sweep("g", ns, nme, qp=True) for ns in sizes] if KSP else None
        gk_enter, gk_sweep = make_sweep("gk", 1, nme) if KSP or KBP else (None, None)
        K2 = KBP and not (KBG and cfg.KBN == 1)  # the two-unit K-split pass (not with kbytes="gate1")
        gk2_enter, gk2_sweep = make_sweep("gk", 2, nme) if K2 else (None, None)

        def make_gchain(gs, ks, k2=False, nl=False):
            @flyc.jit
            def gchain(L, tid, a, b, toks, real, rx, rw1, rs1, rh):
                n = b - a
                kh = i32(H // 32)
                nfull = n // i32(sizes[0])
                rem = n - nfull * i32(sizes[0])
                bor = ((rem >= i32(2)) & (rem <= i32(3)) & (nfull >= i32(1))).select(i32(BORROW), i32(0))
                nfull = nfull - bor
                rem = rem + bor * i32(sizes[0])
                gend = a + nfull * i32(sizes[0])
                if const_expr(MASK):  # a remainder of 5 .. 7 units: one more pass of the chain, masked behind the piece
                    tail = rem > i32(sizes[1])
                    nfull = nfull + tail.select(i32(1), i32(0))
                    gend = tail.select(b, gend)
                    rem = tail.select(i32(0), rem)
                if nfull != i32(0):
                    gs[0][0](L, tid, a, gend, i32(0), kh, toks, rx, rw1, rs1)
                for p_ in range(i32(0), nfull, i32(1)):
                    gs[0][1](L, tid, a + i32(p_) * i32(sizes[0]), i32(p_), gend, (i32(p_) + i32(1)) < nfull, i32(0), kh, toks, real, rx, rw1, rs1, rh)
                ua = a + nfull * i32(sizes[0])
                for i in range_constexpr(1, len(sizes)):  # the rest: passes of 4 (up to two), 2, 1 units
                    cnt = rem // i32(sizes[i])
                    if const_expr(MASK):  # ... or the one pass that holds all of it
                        cnt = (rem > i32(sizes[i + 1] if i + 1 < len(sizes) else 0)).select(i32(1), i32(0))
                    for q_ in range(i32(0), cnt, i32(1)):
                        pu = ua + i32(q_) * i32(sizes[i])
                        pe = b if MASK else pu + i32(sizes[i])
                        if const_expr(ks and sizes[i] == 1):  # wavefront v: K32 groups [v kh / 4, (v + 1) kh / 4)
                            kv = uni(tid // i32(64)) * i32(H // 128)
                            gk_enter(L, tid, pu, pu + i32(1), kv, kv + i32(H // 128), toks, rx, rw1, rs1)
                            gk_sweep(L, tid, pu, i32(0), pu + i32(1), i32(0) != i32(0), kv, kv + i32(H // 128), toks, real, rx, rw1, rs1, rh)
                        elif const_expr(k2 and sizes[i] == 2):  # wavefront v: unit pu + v // 2, K32 groups [(v % 2) kh / 2, +kh / 2)
                            kv = (uni(tid // i32(64)) % i32(2)) * i32(H // 64)
                            gk2_enter(L, tid, pu, pu + i32(2), kv, kv + i32(H // 64), toks, rx, rw1, rs1)
                            gk2_sweep(L, tid, pu, i32(0), pu + i32(2), i32(0) != i32(0), kv, kv + i32(H // 64), toks, real, rx, rw1, rs1, rh)
                        else:
                            if const_expr(nl and sizes[i] == 1):
                                # nla="gate1", the deep one-unit sweep: its layout gives LDS bytes of the default ring to
                                # other wavefronts (chunk buffers 2 .. 5).  Drain the workgroup in front of its first
                                # loads: no load of a sweep of the default layout (the down sweep of an earlier piece of
                                # this rank, an 8-unit pass in front) is in flight for any wavefront when a deep buffer
                                # is staged.  (Its exit is the s_waitcnt vmcnt(0) + barrier "g" of `phases`.)
                                rocdl.s_waitcnt(vmcnt=0)
                                wait_lgkm0()
                                bar("s")
                            gs[i][0](L, tid, pu, pe, i32(0), kh, toks, rx, rw1, rs1)
                            gs[i][1](L, tid, pu, i32(0), pe, i32(0) != i32(0), i32(0), kh, toks, real, rx, rw1, rs1, rh)
                    ua = ua + cnt * i32(sizes[i])
                    rem = (cnt * i32(sizes[i]) >= rem).select(i32(0), rem - cnt * i32(sizes[i]))

            return gchain

        g_plain = make_gchain(gs, False)
        g_ks = make_gchain(gsq, True) if KSP else None
        g_kb = make_gchain(gs, True, K2) if KBP else None
        # nla="gate1": the default chain with the deep-ring one-unit sweep, for the calls of one-unit pieces (ksm = `kb_gate`)
        NLG = cfg.NLG and nme == 1 and sizes == (8, 4, 2, 1) and not KSP and not KBP
        g1n = make_sweep("g", 1, nme, umask=MASK, nlg=True) if NLG else None
        g_nl = make_gchain(gs[:-1] + [g1n], False, nl=True) if NLG else None
        # cfg.dp1: a one-unit piece of a one-row tile as its own straight line (the calls of the gated chain where the
        # build has one: ksm; else every such piece): its one-unit gate / up pass, then the down chain
        DP1C = bool(cfg.dp1 and DP and MASK and not CHAIN and not KSP and not KBP and FWPOS != "post")
        assert not DP1C or NLG, "dp1 needs the gated chain (ZMoeConfig.__post_init__)"

        @flyc.jit
        def phases(L, tid, bid, rkt, a, b, toks, real, one, ksm, rx, rw1, rs1, rw2, rs2, rh, rslab, fr=None):
            # fr (cfg.frontier): (flags, pcap, epoch, slab index of the workgroup's previous piece or -1, this piece's slab index, direct)
            r16 = (tid % i32(64)) % i32(16)
            n = b - a
            if const_expr(KBG):
                if ksm != i32(0):
                    g_kb(L, tid, a, b, toks, real, rx, rw1, rs1, rh)
                else:
                    g_plain(L, tid, a, b, toks, real, rx, rw1, rs1, rh)
            elif const_expr(KBP):
                g_kb(L, tid, a, b, toks, real, rx, rw1, rs1, rh)
            elif const_expr(KSP):
                if ksm != i32(0):
                    g_ks(L, tid, a, b, toks, real, rx, rw1, rs1, rh)
                else:
                    g_plain(L, tid, a, b, toks, real, rx, rw1, rs1, rh)
            elif const_expr(NLG):
                if ksm != i32(0):
                    g_nl(L, tid, a, b, toks, real, rx, rw1, rs1, rh)
                else:
                    g_plain(L, tid, a, b, toks, real, rx, rw1, rs1, rh)
            else:
                g_plain(L, tid, a, b, toks, real, rx, rw1, rs1, rh)
            # Intra-workgroup synchronization (not a wait on peers): each wavefront computed a quarter of the
            # neurons, the D sweeps of every wavefront read all of them.
            rocdl.s_waitcnt(vmcnt=0)
            bar("g")
            kstamp(rkt, bid, tid, ktime.T_AUX2)  # end of the G passes of the (last) piece
            kpst(rkt, tid, 15)
            if const_expr(FRONT):  # every store of the workgroup's previous piece has returned (vmcnt(0) + barrier above): it is complete
                fpub(fr, tid, fr[3], i32(FULLG))
            hrows = r16  # row block mi of h: rows r16 + 16 mi
            if const_expr(nme == 1):  # one row block: the padding rows are not loaded (7 column passes re-read h: 2 % of a
                hrows = [real[0].select(r16, i32(HPAD))]  # tile's traffic at 16 rows, and most of what a second piece costs)
            # cfg.frontier: behind pass cp_ the passes 0 .. cp_ - 1 are stored (every K step of pass cp_ waited for all
            # but its own loads, then the K-step barrier: the stores of the pass before have returned for all four wavefronts)
            if const_expr(DP):
                if (n == i32(1)) & one:  # a piece of one unit (half a K step) of a tile with one real row
                    dp_enter(L, tid, i32(0), i32(NCP), a * i32(2), b * i32(2), hrows, rh, rw2, rs2)
                    for cp_ in range(i32(0), i32(NCP), i32(1)):
                        dp_sweep(L, tid, i32(cp_), i32(cp_), i32(NCP), (i32(cp_) + i32(1)) < i32(NCP), a * i32(2), b * i32(2), hrows, real, rh, rw2, rs2, rslab, fr)
                        kpst(rkt, tid, i32(cp_))
                        if const_expr(FRONT and FWPOS == "post"):
                            fpub(fr, tid, fr[4], i32(cp_) * i32(NBD))
                else:
                    d_enter(L, tid, i32(0), i32(NCP), a * i32(2), b * i32(2), hrows, rh, rw2, rs2)
                    for cp_ in range(i32(0), i32(NCP), i32(1)):
                        d_sweep(L, tid, i32(cp_), i32(cp_), i32(NCP), (i32(cp_) + i32(1)) < i32(NCP), a * i32(2), b * i32(2), hrows, real, rh, rw2, rs2, rslab, fr)
                        kpst(rkt, tid, i32(cp_))
                        if const_expr(FRONT and FWPOS == "post"):
                            fpub(fr, tid, fr[4], i32(cp_) * i32(NBD))
            else:
                d_enter(L, tid, i32(0), i32(NCP), a * i32(2), b * i32(2), hrows, rh, rw2, rs2)
                for cp_ in range(i32(0), i32(NCP), i32(1)):
                    d_sweep(L, tid, i32(cp_), i32(cp_), i32(NCP), (i32(cp_) + i32(1)) < i32(NCP), a * i32(2), b * i32(2), hrows, real, rh, rw2, rs2, rslab, fr)
                    kpst(rkt, tid, i32(cp_))
                    if const_expr(FRONT and FWPOS == "post"):
                        fpub(fr, tid, fr[4], i32(cp_) * i32(NBD))

        def dp1_piece(L, tid, bid, rkt, a, b, toks, real, rx, rw1, rs1, rw2, rs2, rh, rslab, fr):
            dvec, dloads, dchain = DP1F[nme]
            g1 = g1n  # (DP1C implies NLG: g1n exists)
            st = {}

            def pre():  # behind the last K step of the gate / up pass, in front of its h store: pass 0 of the down chain
                st["d"], st["w"] = dvec(tid, a * i32(2)), {0: {}}
                for th in dloads(0, st["d"], rw2, rs2, st["w"][0]):
                    th()

            kh = i32(H // 32)
            rocdl.s_waitcnt(vmcnt=0)  # the entry of the deep one-unit sweep, as make_gchain
            wait_lgkm0()
            bar("s")
            g1[0](L, tid, a, b, i32(0), kh, toks, rx, rw1, rs1)
            g1[1](L, tid, a, i32(0), b, i32(0) != i32(0), i32(0), kh, toks, real, rx, rw1, rs1, rh, None, pre)
            rocdl.s_waitcnt(vmcnt=0)  # as `phases`: h of all four wavefronts is stored (and pass 0 of the chain has arrived)
            bar("g")
            kstamp(rkt, bid, tid, ktime.T_AUX2)
            kpst(rkt, tid, 15)
            if FRONT:
                fpub(fr, tid, fr[3], i32(FULLG))
            dchain(L, tid, a * i32(2), real, rh, rw2, rs2, rslab, rkt, st["d"], st["w"], NCP)

        @flyc.jit
        def phases_dp1(L, tid, bid, rkt, a, b, toks, real, one, ksm, rx, rw1, rs1, rw2, rs2, rh, rslab, fr=None):
            if const_expr(NLG):
                if ((b - a) == i32(1)) & one & (ksm != i32(0)):
                    dp1_piece(L, tid, bid, rkt, a, b, toks, real, rx, rw1, rs1, rw2, rs2, rh, rslab, fr)
                else:
                    phases(L, tid, bid, rkt, a, b, toks, real, one, ksm, rx, rw1, rs1, rw2, rs2, rh, rslab, fr)

        # cfg.dpu: a piece of u = 2 (dpu = 4: or 4; dpu = 8: or 8) units that starts at a multiple of u, in a direct-plan call (its tile:
        # one row block, any number of real rows): its one gate / up pass (the pass `gchain` runs for it: u units), then
        # the down chain.
        DPUC = bool(cfg.DPU and nme == 1 and MASK and not CHAIN and not KSP and not KBP and NLG and not FITS and FWPOS != "post" and DPUF.get(nme))
        assert bool(cfg.DPU) == DPUC or nme != 1, "cfg.DPU names the builds that have the chain"

        def dpu_piece(S, L, tid, bid, rkt, a, b, toks, real, rx, rw1, rs1, rw2, rs2, rh, rslab, fr):
            dvec, dloads, dchain = DPUF[nme]
            gu = gs[sizes.index(2 * S)]  # (MASK: a piece of 2 S units is ONE pass of that size)
            st = {}

            def pre():  # behind the last K step of the gate / up pass, in front of its h store: K step 0 of the down chain
                st["d"], st["w"] = dvec(tid, a * i32(2)), {0: {}}
                sl, wl = dloads(0, 0, st["d"], rw2, rs2, st["w"][0])
                for th in sl + wl:
                    th()

            kh = i32(H // 32)
            gu[0](L, tid, a, b, i32(0), kh, toks, rx, rw1, rs1)  # as `gchain`
            gu[1](L, tid, a, i32(0), b, i32(0) != i32(0), i32(0), kh, toks, real, rx, rw1, rs1, rh, None, pre)
            rocdl.s_waitcnt(vmcnt=0)  # as `phases`: h of all four wavefronts is stored (and K step 0 of the chain has arrived)
            bar("g")
            kstamp(rkt, bid, tid, ktime.T_AUX2)
            kpst(rkt, tid, 15)
            if KPASS and NCP <= DPU_MARK:  # debug build only: THIS piece took the chain (its units; see the field)
                ktime.put(rkt[0], rkt[1], tid, DPU_MARK, fx.Int64(2 * S))
            if FRONT:
                fpub(fr, tid, fr[3], i32(FULLG))
            dchain(L, tid, a * i32(2), S, real, rh, rw2, rs2, rslab, rkt, st["d"], st["w"], NCP)

        base_phases = phases_dp1 if DP1C else phases

        @flyc.jit
        def phases_dpu(L, tid, bid, rkt, a, b, toks, real, one, ksm, rx, rw1, rs1, rw2, rs2, rh, rslab, fr=None):
            # ksm (`piece`, a cfg.DPU build): bit 0 = the call's gate (kb_gate), bit 1 = a direct-plan call
            kg = ksm & i32(1)
            dz = (ksm & i32(2)) != i32(0)
            if const_expr(DPUC and cfg.DPU >= 8):
                if dz & ((b - a) == i32(2)) & ((a & i32(1)) == i32(0)):
                    dpu_piece(1, L, tid, bid, rkt, a, b, toks, real, rx, rw1, rs1, rw2, rs2, rh, rslab, fr)
                else:
                    if dz & ((b - a) == i32(4)) & ((a & i32(3)) == i32(0)):
                        dpu_piece(2, L, tid, bid, rkt, a, b, toks, real, rx, rw1, rs1, rw2, rs2, rh, rslab, fr)
                    else:
                        if dz & ((b - a) == i32(8)) & ((a & i32(7)) == i32(0)):
                            dpu_piece(4, L, tid, bid, rkt, a, b, toks, real, rx, rw1, rs1, rw2, rs2, rh, rslab, fr)
                        else:
                            base_phases(L, tid, bid, rkt, a, b, toks, real, one, kg, rx, rw1, rs1, rw2, rs2, rh, rslab, fr)
            elif const_expr(DPUC and cfg.DPU >= 4):
                if dz & ((b - a) == i32(2)) & ((a & i32(1)) == i32(0)):
                    dpu_piece(1, L, tid, bid, rkt, a, b, toks, real, rx, rw1, rs1, rw2, rs2, rh, rslab, fr)
                else:
                    if dz & ((b - a) == i32(4)) & ((a & i32(3)) == i32(0)):
                        dpu_piece(2, L, tid, bid, rkt, a, b, toks, real, rx, rw1, rs1, rw2, rs2, rh, rslab, fr)
                    else:
                        base_phases(L, tid, bid, rkt, a, b, toks, real, one, kg, rx, rw1, rs1, rw2, rs2, rh, rslab, fr)
            else:
                base_phases(L, tid, bid, rkt, a, b, toks, real, one, kg, rx, rw1, rs1, rw2, rs2, rh, rslab, fr)

        # Chain seams (ZMoeConfig.chain_on).  cm = 0: a piece as above.  cm = 1: gate / up only; the piece's h (in the
        # tile's shared slot) is written back from this XCD's L2 (one buffer_wbl2 sc1 by thread 0: the design assumes
        # that plain stores behind this fence are visible on every XCD), then the rank's early flag is set: nothing of
        # this workgroup waits in front of it.  cm = 2: the tile's owner: gate / up of its own units [a, b) (possibly
        # none), the fence (no dirty line of a shared slot is left in an L2), the wait for the early flags of the
        # tile's other ranks, then the down projection over ALL of the tile's neurons into the tile's one slab.
        @flyc.jit
        def phases_c(L, tid, bid, rkt, a, b, toks, real, one, ksm, rx, rw1, rs1, rw2, rs2, rh, rslab, cm, w, st, g, flags, cuts, epoch, kc):
            r16 = (tid % i32(64)) % i32(16)
            n = b - a
            if const_expr(KBG):
                if ksm != i32(0):
                    g_kb(L, tid, a, b, toks, real, rx, rw1, rs1, rh)
                else:
                    g_plain(L, tid, a, b, toks, real, rx, rw1, rs1, rh)
            elif const_expr(KBP):
                g_kb(L, tid, a, b, toks, real, rx, rw1, rs1, rh)
            elif const_expr(KSP):
                if ksm != i32(0):
                    g_ks(L, tid, a, b, toks, real, rx, rw1, rs1, rh)
                else:
                    g_plain(L, tid, a, b, toks, real, rx, rw1, rs1, rh)
            elif const_expr(NLG):
                if ksm != i32(0):
                    g_nl(L, tid, a, b, toks, real, rx, rw1, rs1, rh)
                else:
                    g_plain(L, tid, a, b, toks, real, rx, rw1, rs1, rh)
            else:
                g_plain(L, tid, a, b, toks, real, rx, rw1, rs1, rh)
            rocdl.s_waitcnt(vmcnt=0)
            bar("g")
            kstamp(rkt, bid, tid, ktime.T_AUX2)  # end of the G passes of the (last) piece: an owner's wait starts here
            hrows = r16
            if const_expr(nme == 1):
                hrows = [real[0].select(r16, i32(HPAD))]
            pubm, cmo, eok = cm == i32(1), cm, tid == i32(0)
            if const_expr(COL):
                # column seams: cm = 3: the rank in front (gate / up of the whole tile, fence, early flag, then the first
                # NCP - kc column passes); cm = 4: the rank behind (no unit; the last kc column passes behind the early
                # flag of the rank in front).  Both run behind the chain code below, which they pass as cm = 1.
                pubm, cmo, eok = (cm == i32(1)) | (cm == i32(3)), (cm >= i32(3)).select(i32(1), cm), (tid == i32(0)) & (cm != i32(4))
            if pubm | ((cm == i32(2)) & (n > i32(0))):
                if tid == i32(0):
                    fx.memory_fence(ordering=fx.AtomicOrdering.Release, syncscope="agent")
            if cmo == i32(1):
                bst(epoch, rsrc(flags, (g + i32(1)) * i32(FLAG_STRIDE)), eok.select((w + i32(1)) * i32(FLAG_STRIDE) + i32(EARLY_OFF), i32(OOB)), AUXF)
            else:
                if cm == i32(2):
                    wait_early(L, tid, w, st, g, flags, cuts, epoch)
                    kstamp(rkt, bid, tid, ktime.T_AUX1)  # ... and ends here
                if cm == i32(2):  # the whole tile, from the shared slot
                    dc_enter(L, tid, i32(0), i32(NCP), i32(0), i32(2 * U), hrows, rh, rw2, rs2)
                    for cp_ in range(i32(0), i32(NCP), i32(1)):
                        dc_sweep(L, tid, i32(cp_), i32(cp_), i32(NCP), (i32(cp_) + i32(1)) < i32(NCP), i32(0), i32(2 * U), hrows, real, rh, rw2, rs2, rslab)
                else:
                    if const_expr(DP):
                        if (n == i32(1)) & one:
                            dp_enter(L, tid, i32(0), i32(NCP), a * i32(2), b * i32(2), hrows, rh, rw2, rs2)
                            for cp_ in range(i32(0), i32(NCP), i32(1)):
                                dp_sweep(L, tid, i32(cp_), i32(cp_), i32(NCP), (i32(cp_) + i32(1)) < i32(NCP), a * i32(2), b * i32(2), hrows, real, rh, rw2, rs2, rslab)
                        else:
                            d_enter(L, tid, i32(0), i32(NCP), a * i32(2), b * i32(2), hrows, rh, rw2, rs2)
                            for cp_ in range(i32(0), i32(NCP), i32(1)):
                                d_sweep(L, tid, i32(cp_), i32(cp_), i32(NCP), (i32(cp_) + i32(1)) < i32(NCP), a * i32(2), b * i32(2), hrows, real, rh, rw2, rs2, rslab)
                    else:
                        d_enter(L, tid, i32(0), i32(NCP), a * i32(2), b * i32(2), hrows, rh, rw2, rs2)
                        for cp_ in range(i32(0), i32(NCP), i32(1)):
                            d_sweep(L, tid, i32(cp_), i32(cp_), i32(NCP), (i32(cp_) + i32(1)) < i32(NCP), a * i32(2), b * i32(2), hrows, real, rh, rw2, rs2, rslab)

            if const_expr(COL):
                if cm >= i32(3):
                    if cm == i32(4):
                        wait_early(L, tid, w, st, g, flags, cuts, epoch)
                        kstamp(rkt, bid, tid, ktime.T_AUX1)
                    c0 = (cm == i32(4)).select(i32(NCP) - kc, i32(0))
                    c1 = (cm == i32(3)).select(i32(NCP) - kc, i32(NCP))
                    dc_enter(L, tid, c0, c1, i32(0), i32(2 * U), hrows, rh, rw2, rs2)
                    for cp_ in range(c0, c1, i32(1)):
                        dc_sweep(L, tid, i32(cp_), i32(cp_) - c0, c1, (i32(cp_) + i32(1)) < c1, i32(0), i32(2 * U), hrows, real, rh, rw2, rs2, rslab)

        return phases_c if CHAIN else phases_dpu if cfg.DPU else phases_dp1 if DP1C else phases

    # ---- chain seams: the owner of tile st (its last rank) polls the EARLY flags of the lower ranks that hold units
    #      of it: lane i looks at rank w - 1 - i (its cut words say whether it holds units of the tile; at most
    #      U < 256 ranks do).  An early flag is set by a workgroup in front of everything it waits for and depends on
    #      nothing: the wait graph has depth 1.  A deadline sets the status word (ZMoe.finish relaunches / raises).
    @flyc.jit
    def wait_early(L, tid, w, st, g, flags, cuts, epoch):
        rfl = rsrc(flags, (g + i32(1)) * i32(FLAG_STRIDE))
        r = w - i32(1) - tid
        cv = fx.Vector(bld(rsrc(cuts, (i32(CUT_HDR + 1) + g) * i32(4)), (r >= i32(0)).select((i32(CUT_HDR) + r) * i32(4), i32(OOB)), T.vec(2, T.i32), AUXF))
        ca, cb = i32(cv[0]) & i32(CMASK), i32(cv[1]) & i32(CMASK)
        need = (r >= i32(0)) & (fx.max(ca, st * i32(U)) < fx.min(cb, (st + i32(1)) * i32(U)))
        fo = need.select((r + i32(1)) * i32(FLAG_STRIDE) + i32(EARLY_OFF), i32(OOB))
        pend = i32(1)
        t0 = now()
        while (pend != i32(0)) & ((now() - t0) < fx.Int64(DEADLINE)):
            if tid == i32(0):
                lds_st(L, i32(LCTL), i32(0))
            wait_lgkm0()
            gpu.barrier()
            f = i32(bld(rfl, fo, T.i32, AUXF))
            if need & (f != epoch):
                lds_st(L, i32(LCTL), i32(1))
            wait_lgkm0()
            gpu.barrier()
            pend = uni(lds_ld(L, i32(LCTL)))
            gpu.barrier()
            if pend != i32(0):
                rocdl.s_sleep(1)
        if pend != i32(0):
            bst(i32(1), rfl, (tid == i32(0)).select(i32(0), i32(OOB)), AUXF)  # status: deadline

    # ---- debug build only (cfg.dump_h): h[sorted row][neuron] of the piece, as the D sweeps read it
    @flyc.jit
    def dump_h(tid, st, a, b, nme, rh, rhd, rsid, M):
        per_row = (b - a) * i32(C // 4)  # 8 B groups (4 neurons) per row
        for i_ in range(i32(0), per_row * i32(BM), i32(256)):
            idx = i32(i_) + tid
            row = idx // per_row
            n4 = (idx - row * per_row) * i32(4)
            # padding rows: 0 (their h is not computed for skipped row blocks, and not stored for one-block tiles)
            real_ = (i32(bld(rsid, (row < i32(BM)).select((st * i32(BM) + row) * i32(4), i32(OOB)), T.i32)) & i32(0xFFFFFF)) < M
            if const_expr(HK):  # K32-major h scratch: the 4 neurons a C + n4 ..+4 of the row
                nn = a * i32(C) + n4
                v = bld(rh, ((row < nme * i32(16)) & (row < i32(BM)) & real_).select((nn >> i32(5)) * i32(HG) + row * i32(64) + (nn & i32(31)) * i32(2), i32(OOB)), T.vec(2, T.i32))
            else:
                v = bld(rh, ((row < nme * i32(16)) & (row < i32(BM)) & real_).select((row * i32(I) + a * i32(C) + n4) * i32(2), i32(OOB)), T.vec(2, T.i32))
            bst(v, rhd, (row < i32(BM)).select((st * i32(BM) + row) * i32(I * 2) + (a * i32(C) + n4) * i32(2), i32(OOB)))

    phases = [make_phases(n) for n in range(1, nm + 1)]

    # cfg.fit: the phases of a tile with nme real row blocks, as an if / else chain: the compiler then knows that a tile
    # runs ONE of them, and the rows of the blocks a short tile does not have are not kept in registers through its
    # (wide) sweeps.  (With the sequence of independent ifs of the plain build the BM 128 fit build spilled 10 VGPRs.)
    @flyc.jit
    def run_phases(n, nme, L, tid, bid, rkt, a, b, toks, real, one, ksm, rx, rw1, rs1, rw2, rs2, rh, rslab):
        if const_expr(n == nm):
            if nme == i32(n):
                phases[n - 1](L, tid, bid, rkt, a, b, toks, real, one, ksm, rx, rw1, rs1, rw2, rs2, rh, rslab)
        else:
            if nme == i32(n):
                phases[n - 1](L, tid, bid, rkt, a, b, toks[:n], real[:n], one, ksm, rx, rw1, rs1, rw2, rs2, rh, rslab)
            else:
                run_phases(n + 1, nme, L, tid, bid, rkt, a, b, toks, real, one, ksm, rx, rw1, rs1, rw2, rs2, rh, rslab)

    # ---- one piece = (tile st, units [a, b)), partial -> slab st + w
    @flyc.jit
    def piece(L, tid, bid, rkt, hcap, st, a, b, w, M, ksm, x, w1, s1, w2, s2, sorted_ids, sorted_e, ws, hs, dbg, direct, topk_ids, rtb, cm=None, g=None, flags=None, cuts=None, epoch=None, rcf=None, tlt=None, sbv=None, hbv=None, kc=None, fr=None):
        r16 = (tid % i32(64)) % i32(16)
        dm = direct != i32(0)  # a direct plan: the workgroup's own (plan_routes, plan_tokens), not the sorter's buffers
        if const_expr(bool(cfg.DPU)):  # cfg.dpu: the phases of such a build read bit 1 of ksm: a direct-plan call (phases_dpu)
            ksm = ksm | dm.select(i32(2), i32(0))
        if const_expr(KPASS):  # per-piece stamps: record g + 2 (st + w) of the debug buffer (two 64 B records per piece)
            rkt = [rkt, i32(gpu.grid_dim.x) + (st + w) * i32(2)]
        if const_expr(FITS):  # the plan tail's sub-tile: first 16-row block in the sorted rows | real blocks << 24
            ent = uni(bld(rcf, dm.select(i32(OOB), (tlt + st) * i32(4)), T.i32, AUXF))
            b0, nbk = (ent & i32(0xFFFFFF)) * i32(16), ent >> i32(24)
            e = uni(bld(rsrc(sorted_e), dm.select(i32(0), (b0 // i32(BM)) * i32(4)), T.i32))
        else:
            e = uni(bld(rsrc(sorted_e), dm.select(i32(0), st * i32(4)), T.i32))  # global expert id (the plan tail maps masked sorts)
        rsid = rsrc(sorted_ids)
        if const_expr(DIRECT):
            te = i32(0)  # expert | rows << 10 | first row in SR << 20
            if const_expr(D1):
                te = uni(lds_ld(L, i32(PL + PL_TE) + st * i32(4)))
            sr = i32(PL + PL_SR if D1 else 0) + ((te >> i32(20)) & i32(1023)) * i32(4)
            if const_expr(D2):
                if direct == i32(2):
                    te = tile_direct(L, tid, st, M, topk_ids, rtb)  # the rows' tokens at SC_SR
                    skew(tid, "sr")
                sr = (direct == i32(2)).select(i32(SC_SR), sr)
            e = dm.select(te & i32(1023), e)
            cnt = (te >> i32(10)) & i32(1023)
        toks, real = [], []
        for mi in range_constexpr(nm):
            r = i32(mi * 16) + r16
            if const_expr(FITS):
                roff = dm.select(i32(0), (b0 + r) * i32(4))
            else:
                roff = dm.select(i32(0), (st * i32(BM) + r) * i32(4))
            tok = i32(bld(rsid, roff, T.i32)) & i32(0xFFFFFF)
            if const_expr(FITS):
                tok = (i32(mi) < nbk).select(tok, M)  # rows behind the sub-tile: padding
            if const_expr(DIRECT):
                tl = i32(lds_ld(L, sr + (r < cnt).select(r, i32(0)) * i32(4))) & i32(0xFFFFFF)
                tok = dm.select((r < cnt).select(tl, M), tok)
            toks.append(tok)  # padding rows carry token id M: X reads 0 by bounds check
            real.append(tok < M)
        if const_expr(bool(DIRECT and LSYNC and FP4)):
            # cfg.lds_sync: the reads of the rows' tokens (route plan: the table behind the ring; token plan: SC_SR;
            # sorter plan: dead reads of LDS byte 0 ..) are complete before this wavefront issues the first load of the
            # piece.  (MXFP4: the first loads of a pass are ring loads, which do not depend on the rows.  The bf16
            # passes start with the operand loads, which do: their ISA is left as it is.)
            wait_lgkm0()
        if const_expr(SRS):
            # Token plan (cfg.sr_sync): SC_SR lies inside the LDS that the sweeps load into (BM 16: fragments 1, 2 of
            # wavefront 0's first ring slot; BM 32 / 64: the second chunk buffer).  Every wavefront has read its rows'
            # tokens before any wavefront issues the first asynchronous load of this piece.
            if direct == i32(2):
                if const_expr(not (LSYNC and FP4)):
                    wait_lgkm0()
                bar("p")
        nme = i32(1)  # 16-row blocks with real rows: the sorter pads an expert's rows at the END of its last tile
        if const_expr(FITS):
            nme = nbk
            # one real row (rows are filled from 0, padding at the end): the tile's second row is padding
            one = (uni(bld(rsid, dm.select(i32(0), (b0 + i32(1)) * i32(4)), T.i32)) & i32(0xFFFFFF)) >= M
        else:
            for mi in range_constexpr(1, nm):
                head = uni(bld(rsid, dm.select(i32(0), (st * i32(BM) + i32(mi * 16)) * i32(4)), T.i32)) & i32(0xFFFFFF)
                nme = nme + (head < M).select(i32(1), i32(0))
        if const_expr(DIRECT):
            nme = dm.select(fx.max(i32(1), fx.min(i32(nm), (cnt + i32(15)) // i32(16))), nme)
        if const_expr(not FITS):
            # one real row (rows are filled from 0, padding at the end): the tile's second row is padding
            one = (uni(bld(rsid, dm.select(i32(0), (st * i32(BM) + i32(1)) * i32(4)), T.i32)) & i32(0xFFFFFF)) >= M
        if const_expr(DIRECT):
            one = dm.select(cnt == i32(1), one)
        rx = rsrc(x, M * i32(H * 2))
        rw1 = rsrc(w1 + fx.Int64(e) * fx.Int64(cfg.w1_bytes), i32(cfg.w1_bytes))
        rw2 = rsrc(w2 + fx.Int64(e) * fx.Int64(cfg.w2_bytes), i32(cfg.w2_bytes))
        rs1 = rsrc(s1 + fx.Int64(e) * fx.Int64(cfg.s1_bytes), i32(cfg.s1_bytes)) if FP4 else None
        rs2 = rsrc(s2 + fx.Int64(e) * fx.Int64(cfg.s2_bytes), i32(cfg.s2_bytes)) if FP4 else None
        if const_expr(FITS):  # slabs of sub-tiles: the stride of their height
            rslab = rsrc(ws + fx.Int64(st + w) * fx.Int64(sbv), sbv)
        elif const_expr(COL):  # the rank behind a column seam writes its column passes into the slab of the rank in front
            rslab = rsrc(ws + fx.Int64(st + w - (cm == i32(4)).select(i32(1), i32(0))) * fx.Int64(SB), i32(SB))
        else:
            rslab = rsrc(ws + fx.Int64(st + w) * fx.Int64(SB), i32(SB))
        # h scratch of this workgroup (BM rows x I, bf16), plain stores and loads.  The slot is (physical XCD,
        # launch id of a worker, < hcap = the workers the buffer was sized for): unique per workgroup and the same
        # for every g, and its cache lines are only ever touched from one XCD, so a plain load
        # reads what this piece stored.
        xcd = uni(xcc_id()) % i32(cfg.XCDS)
        if const_expr(CHAIN):
            # a cut tile's h: the tile's shared slot (behind the XCDS * hcap private ones), written by every rank that
            # holds units of it, read by its owner.  Whole tiles keep the private scratch.
            rh = rsrc(hs + fx.Int64((cm != i32(0)).select(i32(cfg.XCDS) * hcap + st, xcd * hcap + bid)) * fx.Int64(cfg.h_bytes), i32(cfg.h_bytes))
            for n in range_constexpr(1, nm + 1):
                if nme == i32(n):
                    phases[n - 1](L, tid, bid, rkt, a, b, toks, real, one, ksm, rx, rw1, rs1, rw2, rs2, rh, rslab, cm, w, st, g, flags, cuts, epoch, i32(0) if kc is None else kc)
        else:
            if const_expr(FITS):  # h scratch slots of sub-tiles: the stride of their height (as the slabs)
                rh = rsrc(hs + fx.Int64(xcd * hcap + bid) * fx.Int64(hbv), hbv)
            else:
                rh = rsrc(hs + fx.Int64(xcd * hcap + bid) * fx.Int64(cfg.h_bytes), i32(cfg.h_bytes))
            if const_expr(FITS):
                run_phases(1, nme, L, tid, bid, rkt, a, b, toks, real, one, ksm, rx, rw1, rs1, rw2, rs2, rh, rslab)
            elif const_expr(FRONT):
                fr5 = [fr[0], fr[1], fr[2], fr[3], st + w, fr[4]]
                for n in range_constexpr(1, nm + 1):
                    if nme == i32(n):
                        phases[n - 1](L, tid, bid, rkt, a, b, toks, real, one, ksm, rx, rw1, rs1, rw2, rs2, rh, rslab, fr5)
            else:
                for n in range_constexpr(1, nm + 1):
                    if nme == i32(n):
                        phases[n - 1](L, tid, bid, rkt, a, b, toks, real, one, ksm, rx, rw1, rs1, rw2, rs2, rh, rslab)
        if cfg.dump_h:
            dump_h(tid, st, a, b, nme, rh, rsrc(dbg), rsid, M)

    # ---- route plan (direct == 1; decode: M <= BM, M * K <= 256; routes to experts the mask disables are dropped).  Lane i = route i = (token i // K, slot
    #      i % K).  Every workgroup derives the same plan from the top-k ids, in its own LDS, with two scans:
    #        row  = routes of the same expert in front of mine; rows = all of them; leader = the first one
    #        tile = leaders with a smaller expert id (tiles in expert order, as the sorter); base = routes of
    #               smaller experts (= the sorted position of the tile's first row)
    #      Tables: SR[sorted row] = token | slot << 24; RP[route] = tile | row << 16 (-1: dropped);
    #      TE[tile] = expert | rows << 10 | base << 20.  -> tiles | error << 16 (an expert with more than BM rows).
    @flyc.jit
    def plan_routes(L, tid, M, topk_ids, rmk):
        n = M * i32(K)
        e = i32(bld(rsrc(topk_ids, n * i32(4)), (tid < n).select(tid * i32(4), i32(OOB)), T.i32))
        valid = (tid < n) & (e >= i32(0)) & (e < i32(cfg.E))
        # expert mask: a route to a disabled expert is dropped like a route with no expert
        mw = i32(bld(rmk, valid.select((e >> i32(5)) * i32(4), i32(OOB)), T.i32))
        valid = valid & (((mw >> (e & i32(31))) & i32(1)) != i32(0))
        lds_st(L, tid * i32(4), valid.select(e, i32(-1)))  # scratch: the chunk buffers (no sweep is running)
        wait_lgkm0()
        bar("p")
        nit = (n + i32(PLB - 1)) // i32(PLB)  # PLB entries per iteration (cells of the lanes beyond n hold "no entry")
        for it_, sa in range(i32(0), nit, i32(1), init=[i32(0), i32(0)]):
            j0 = i32(it_) * i32(PLB)
            ks = [fx.Vector(lds_ld(L, (j0 + i32(4 * q)) * i32(4), v4i(), 16)) for q in range_constexpr(PLB // 4)]
            r_, c_ = sa[0], sa[1]
            for c in range_constexpr(PLB):
                same = valid & (i32(ks[c // 4][c % 4]) == e)
                r_ = r_ + (same & ((j0 + i32(c)) < tid)).select(i32(1), i32(0))
                c_ = c_ + same.select(i32(1), i32(0))
            ra = yield [r_, c_]
        row, cnt = ra[0], ra[1]
        lead = valid & (row == i32(0))
        lds_st(L, i32(1024) + tid * i32(4), lead.select(e, i32(BIG)))
        if tid == i32(0):
            lds_st(L, i32(2048), i32(0))
        wait_lgkm0()
        bar("p")
        if valid & (cnt > i32(BM)):
            lds_st(L, i32(2048), i32(1))
        for it_, sb in range(i32(0), nit, i32(1), init=[i32(0), i32(0), i32(0)]):
            j0 = i32(it_) * i32(PLB)
            ks = [fx.Vector(lds_ld(L, (j0 + i32(4 * q)) * i32(4), v4i(), 16)) for q in range_constexpr(PLB // 4)]
            ls = [fx.Vector(lds_ld(L, i32(1024) + (j0 + i32(4 * q)) * i32(4), v4i(), 16)) for q in range_constexpr(PLB // 4)]
            t_, b_, n_ = sb[0], sb[1], sb[2]
            for c in range_constexpr(PLB):
                kj, lj = i32(ks[c // 4][c % 4]), i32(ls[c // 4][c % 4])
                t_ = t_ + (lj < e).select(i32(1), i32(0))
                b_ = b_ + ((kj >= i32(0)) & (kj < e)).select(i32(1), i32(0))
                n_ = n_ + (lj != i32(BIG)).select(i32(1), i32(0))
            rb = yield [t_, b_, n_]
        tile, base, nt = rb[0], rb[1], rb[2]
        dump = i32(3072) + tid * i32(4)  # lanes without an entry write here
        lds_st(L, valid.select(i32(PL + PL_SR) + (base + row) * i32(4), dump), (tid // i32(K)) | ((tid % i32(K)) << i32(24)))
        lds_st(L, i32(PL + PL_RP) + tid * i32(4), valid.select(tile | (row << i32(16)), i32(-1)))
        lds_st(L, lead.select(i32(PL + PL_TE) + tile * i32(4), dump), e | (cnt << i32(10)) | (base << i32(20)))
        wait_lgkm0()
        bar("p")
        ntu = uni(nt)
        err = uni(lds_ld(L, i32(2048)))
        if const_expr(SR1):
            # cfg.sr_sync: the error word lies in the first chunk buffer (the quarter that wavefront 2 stages).
            # Every wavefront has read it before any wavefront issues the first asynchronous load of a sweep (a
            # route-plan piece starts without a barrier).  Without it a late wavefront read operand bytes: status 2,
            # a needless recomputation through the sorter (found with ZMoeConfig.wskew; never seen on a shared GPU).
            wait_lgkm0()
            bar("p")
        return ntu | (err << i32(16))

    # ---- token plan (direct == 2; decode: M <= 256 tokens, E <= 256 experts, K <= 8; a token names an ENABLED expert
    #      at most once: else the status word sends the call through the sorter).  Same layout as the sorter's:
    #      tiles in expert order, an expert's rows in token order, BM rows per tile.
    #        every workgroup, at its start (plan_tokens): lane t builds token t's 256-bit expert mask; lane e
    #          counts the tokens that name expert e (cnt) and prefix-sums the tiles of the experts in front of it
    #          (first); cnt | first << 12 goes to the workgroup's own KiB of global memory (rtb);
    #        a worker, per piece (tile_direct): the expert that owns the tile, and its rows' tokens;
    #        a reducer, per token row (route_direct): the (tile, row) of the token's K routes.
    #      All of it is arithmetic over lanes (compare, count, prefix sum through LDS): no search, no atomics.
    def own_ids(tid, M, topk_ids):
        """The K expert ids of token `tid` (lanes beyond M: none) -> (ids, valid)."""
        rid = rsrc(topk_ids, M * i32(K * 4))
        if K % 4 == 0:
            vs = [fx.Vector(bld(rid, (tid < M).select(tid * i32(K * 4) + i32(q * 16), i32(OOB)), v4i())) for q in range(K // 4)]
            ids = [i32(vs[s_ // 4][s_ % 4]) for s_ in range(K)]
        else:  # (a 16 B load of the last token would reach behind the resource)
            ids = [i32(bld(rid, (tid < M).select(tid * i32(K * 4) + i32(s_ * 4), i32(OOB)), T.i32)) for s_ in range(K)]
        return ids, [(tid < M) & (ids[s_] >= i32(0)) & (ids[s_] < i32(E)) for s_ in range(K)]

    def names(ids, val, e):  # the token names expert e
        hit = val[0] & (ids[0] == e)
        for s_ in range(1, K):
            hit = hit | (val[s_] & (ids[s_] == e))
        return hit

    def prefix_sum(L, tid, x):
        """x: a value per lane (>= 0) -> (sum over the lanes in front of mine, sum over all 256 lanes): groups of 16
        lanes, then the 16 group totals; two LDS round trips."""
        g16, r = tid // i32(16), tid % i32(16)
        lds_st(L, i32(SC_S1) + tid * i32(4), x)
        wait_lgkm0()
        bar("p")
        grp = [fx.Vector(lds_ld(L + g16 * i32(64), SC_S1 + q * 16, v4i(), 16)) for q in range(4)]
        pre, tot = i32(0), i32(0)
        for c in range(16):
            v_ = i32(grp[c // 4][c % 4])
            tot = tot + v_
            pre = pre + (i32(c) < r).select(v_, i32(0))
        lds_st((r == i32(0)).select(L + i32(SC_S2) + g16 * i32(4), L + i32(SC_DUMP) + tid * i32(16)), 0, tot)
        wait_lgkm0()
        bar("p")
        tots = [fx.Vector(lds_ld(L, SC_S2 + q * 16, v4i(), 16)) for q in range(4)]
        all_ = i32(0)
        for c in range(16):
            v_ = i32(tots[c // 4][c % 4])
            all_ = all_ + v_
            pre = pre + (i32(c) < g16).select(v_, i32(0))
        wait_lgkm0()  # my reads are done before the scratch is written again
        return pre, uni(all_)

    def _hx(hx):  # rows of a token-plan tile: the build's BM, or (cfg.fit) the height the plan picked
        return i32(BM) if hx is None else hx

    @flyc.jit
    def plan_tokens(L, tid, M, topk_ids, rtb, rmk, g):
        ids, val = own_ids(tid, M, topk_ids)
        mk = [fx.Vector(bld(rmk, i32(16 * h_), v4i())) for h_ in range(2)]  # the expert mask: 256 bits, wave-uniform
        dup = val[0] & (tid < i32(0))
        for s1_ in range_constexpr(K):
            for s2_ in range_constexpr(s1_ + 1, K):
                dup = dup | (val[s1_] & val[s2_] & (ids[s1_] == ids[s2_]))
        words = [i32(0)] * 8
        for s_ in range_constexpr(K):
            bit, wi = i32(1) << (ids[s_] & i32(31)), ids[s_] >> i32(5)
            words = [words[w_] | (val[s_] & (wi == i32(w_))).select(bit, i32(0)) for w_ in range(8)]
        # a token names only ENABLED experts: a disabled expert has no rows, hence no tile (cnt = 0 in the table)
        words = [words[w_] & i32(mk[w_ // 4][w_ % 4]) for w_ in range(8)]
        for h_ in range_constexpr(2):
            lds_st(L, i32(SC_BT + h_ * 16) + tid * i32(32), fx.Vector.from_elements(words[4 * h_ : 4 * h_ + 4], fx.Int32), 16)
        if tid == i32(0):
            lds_st(L, i32(SC_X + 4), i32(0))
        wait_lgkm0()
        bar("p")
        if dup:
            lds_st(L, i32(SC_X + 4), i32(1))
        # lane e: the tokens that name expert e (masks of the lanes beyond M are empty)
        wsel, sh = L + (tid >> i32(5)) * i32(4), tid & i32(31)
        for t0_, sc in range(i32(0), M, i32(16), init=[i32(0)]):
            c_ = sc[0] if isinstance(sc, (list, tuple)) else sc
            rd = [lds_ld(wsel + i32(t0_) * i32(32), SC_BT + c * 32) for c in range_constexpr(16)]
            for c in range_constexpr(16):
                c_ = c_ + ((i32(rd[c]) >> sh) & i32(1))
            rc = yield [c_]
        cnt = rc[0] if isinstance(rc, (list, tuple)) else rc
        if const_expr(FIT):
            # 16-row tiles | BM-row tiles << 16 of every expert, one prefix sum; BM-row tiles iff the 16-row tiles exceed the grid
            pre, tot = prefix_sum(L, tid, ((cnt + i32(15)) // i32(16)) | (((cnt + i32(BM - 1)) // i32(BM)) << i32(16)))
            tall = (tot & i32(0xFFFF)) > g
            first = tall.select(pre >> i32(16), pre & i32(0xFFFF))
            nt = tall.select(tot >> i32(16), tot & i32(0xFFFF))
            bst(cnt | (first << i32(12)) | (tall.select(i32(1), i32(0)) << i32(24)), rtb, tid * i32(4))
        else:
            first, nt = prefix_sum(L, tid, (cnt + i32(BM - 1)) // i32(BM))
            # (the table is read behind a s_waitcnt vmcnt(0) + barrier: tile_direct, or drain() in front of the reduction)
            bst(cnt | (first << i32(12)), rtb, tid * i32(4))
        return nt | (uni(lds_ld(L, i32(SC_X + 4))) << i32(16))

    @flyc.jit
    def tile_direct(L, tid, st, M, topk_ids, rtb):
        """Tile st -> expert | rows << 10 (wave-uniform); its rows' tokens at SC_SR."""
        rocdl.s_waitcnt(vmcnt=0)  # no load of a finished sweep still writes the scratch; the plan table is stored
        wait_lgkm0()
        bar("p")
        tb = i32(bld(rtb, tid * i32(4), T.i32))  # lane e: expert e
        ids, val = own_ids(tid, M, topk_ids)  # lane t: token t (issued with the table load: one round trip)
        cnt, first = tb & i32(0xFFF), tb >> i32(12)
        if const_expr(FIT):  # the expert's tile height: bit 24 of its entry (BM rows), else 16
            first = first & i32(0xFFF)
            sh = ((tb >> i32(24)) & i32(1)).select(i32(BM.bit_length() - 1), i32(4))
            hit = (first <= st) & (st < first + ((cnt + (i32(1) << sh) - i32(1)) >> sh))
            lds_st(hit.select(L + i32(SC_X), L + i32(SC_DUMP) + tid * i32(16)), 0, tid | ((st - first) << i32(10)) | (cnt << i32(16)) | (sh << i32(28)))
            wait_lgkm0()
            bar("p")
            x_ = uni(lds_ld(L, i32(SC_X)))
            hx = i32(1) << ((x_ >> i32(28)) & i32(7))
            e, r0, ce = x_ & i32(0x3FF), ((x_ >> i32(10)) & i32(0x3F)) * hx, (x_ >> i32(16)) & i32(0xFFF)
        else:
            hx = None
            hit = (first <= st) & (st < first + (cnt + i32(BM - 1)) // i32(BM))
            lds_st(hit.select(L + i32(SC_X), L + i32(SC_DUMP) + tid * i32(16)), 0, tid | ((st - first) << i32(10)) | (cnt << i32(16)))
            wait_lgkm0()
            bar("p")
            x_ = uni(lds_ld(L, i32(SC_X)))
            e, r0, ce = x_ & i32(0x3FF), ((x_ >> i32(10)) & i32(0x3F)) * i32(BM), x_ >> i32(16)
        mine = names(ids, val, e)
        row, _ = prefix_sum(L, tid, mine.select(i32(1), i32(0)))
        row = row - r0
        lds_st((mine & (row >= i32(0)) & (row < _hx(hx))).select(L + i32(SC_SR) + row * i32(4), L + i32(SC_DUMP) + tid * i32(16)), 0, tid)
        wait_lgkm0()
        bar("p")
        return e | (fx.min(_hx(hx), ce - r0) << i32(10))

    @flyc.jit
    def route_direct(L, tid, t, M, topk_ids, rtb):
        """Token row t -> SC_RP[slot] = tile | row << 16 of its K routes (-1: no such expert).  row = the tokens in
        front of t that name the same expert: counted per lane (16 bits per slot), summed over the lanes."""
        rid = rsrc(topk_ids, M * i32(K * 4))
        ids, val = own_ids(tid, M, topk_ids)
        es = [bld(rid, (t * i32(K) + i32(s_)) * i32(4), T.i32) for s_ in range_constexpr(K)]
        es = [uni(v_) for v_ in es]
        oke = [(es[s_] >= i32(0)) & (es[s_] < i32(E)) for s_ in range_constexpr(K)]
        tbs = [bld(rtb, oke[s_].select(es[s_] * i32(4), i32(OOB)), T.i32) for s_ in range_constexpr(K)]
        tbs = [uni(v_) for v_ in tbs]
        oke = [oke[s_] & ((tbs[s_] & i32(0xFFF)) != i32(0)) for s_ in range_constexpr(K)]  # no rows: an expert the mask disables
        dw = [i32(0)] * 4
        for s_ in range_constexpr(K):
            f_ = (tid < t) & names(ids, val, es[s_])
            dw[s_ // 2] = dw[s_ // 2] | f_.select(i32(1 << (16 * (s_ % 2))), i32(0))
        g16, r = tid // i32(16), tid % i32(16)
        lds_st(L, i32(SC_C) + tid * i32(16), fx.Vector.from_elements(dw, fx.Int32), 16)
        wait_lgkm0()
        bar("p")
        acc = [i32(0)] * 4
        for c in range_constexpr(16):
            v_ = fx.Vector(lds_ld(L + g16 * i32(256), SC_C + c * 16, v4i(), 16))
            acc = [acc[i] + i32(v_[i]) for i in range(4)]
        lds_st((r == i32(0)).select(L + i32(SC_C2) + g16 * i32(16), L + i32(SC_DUMP) + tid * i32(16)), 0, fx.Vector.from_elements(acc, fx.Int32), 16)
        wait_lgkm0()
        bar("p")
        tot = [i32(0)] * 4
        for c in range_constexpr(16):
            v_ = fx.Vector(lds_ld(L, SC_C2 + c * 16, v4i(), 16))
            tot = [tot[i] + i32(v_[i]) for i in range(4)]
        for s_ in range_constexpr(K):
            row = uni((tot[s_ // 2] >> i32(16 * (s_ % 2))) & i32(0xFFFF))
            if const_expr(FIT):
                sh = ((tbs[s_] >> i32(24)) & i32(1)).select(i32(BM.bit_length() - 1), i32(4))
                lds_st(L, i32(SC_RP + 4 * s_), oke[s_].select((((tbs[s_] >> i32(12)) & i32(0xFFF)) + (row >> sh)) | ((row & ((i32(1) << sh) - i32(1))) << i32(16)), i32(-1)))
            else:
                lds_st(L, i32(SC_RP + 4 * s_), oke[s_].select(((tbs[s_] >> i32(12)) + row // i32(BM)) | ((row % i32(BM)) << i32(16)), i32(-1)))
        wait_lgkm0()
        bar("p")

    # ---- end of work: my slab stores are complete (all four wavefronts), then one plain sc1 flag store
    @flyc.jit
    def drain():
        rocdl.s_waitcnt(vmcnt=0)  # every slab store of this wavefront acknowledged
        wait_lgkm0()
        bar("d")  # ... and of the other three

    @flyc.jit
    def publish(tid, w, ge, rflags, epoch):
        bst(epoch, rflags, ((tid == i32(0)) & (w < ge)).select((w + i32(1)) * i32(FLAG_STRIDE), i32(OOB)), AUXF)

    # ---- reducers only: poll the flags of all workers (ranks < ge), 256 per round (lane i polls rank base + i)
    @flyc.jit
    def wait_workers(L, tid, ge, rflags, epoch):
        base = i32(0)
        t0 = now()
        # the clock read (deadline) also keeps the poll load inside the loop: LLVM hoists a load that is the whole body
        while (base < ge) & ((now() - t0) < fx.Int64(DEADLINE)):
            if tid == i32(0):
                lds_st(L, i32(LCTL), i32(0))
            wait_lgkm0()
            gpu.barrier()
            r = base + tid
            f = i32(bld(rflags, (r < ge).select((r + i32(1)) * i32(FLAG_STRIDE), i32(OOB)), T.i32, AUXF))
            if (r < ge) & (f != epoch):
                lds_st(L, i32(LCTL), i32(1))
            wait_lgkm0()
            gpu.barrier()
            pend = uni(lds_ld(L, i32(LCTL)))
            gpu.barrier()  # every wavefront has read the poll word before lane 0 clears it for the next round
            if pend != i32(0):
                rocdl.s_sleep(1)
            base = base + (pend == i32(0)).select(i32(256), i32(0))
        return (base < ge).select(i32(1), i32(0))  # 0 = all workers done; 1 = deadline

    def slab_row(rs, ok, col, j, sb=None):  # quad `col` of the token's row in the slab of the tile's j-th writer
        if RQ:  # block-contiguous slab: the quad's record, then the quad in it (the row's part is in the resource)
            return bld(rs, ok.select(blk_unit(col >> i32(2)) + j * (i32(SB) if sb is None else sb), i32(OOB)), v4f(), AUXR)
        return bld(rs, ok.select(col * i32(4) + j * (i32(SB) if sb is None else sb), i32(OOB)), v4f(), AUXR)

    def vsum(acc, parts):  # parts = (slab row, routing weight); all loads are issued before the first add
        for part, wt in parts:
            acc = acc + fx.Vector(part) * wt
        return acc

    # half-precision slab: quad `col` of a row lives in the 16 B slot (col // 8) * 4 + col % 4, in its dwords 0, 1
    # (even block of the pair: col % 8 < 4) or 2, 3 (odd block)
    def slab_slot(rs, ok, slot, j, sb=None):
        if RQ:
            return fx.Vector(bld(rs, ok.select(blk_unit(slot) + j * (i32(SB) if sb is None else sb), i32(OOB)), v4i(), AUXR))
        return fx.Vector(bld(rs, ok.select(slot * i32(16) + j * (i32(SB) if sb is None else sb), i32(OOB)), v4i(), AUXR))

    def slab_quad(rs, ok, col, j, sb=None, cst=None, s=None):  # one quad of a slot (the reducer path of small shares)
        sl = (col // i32(8)) * i32(4) + col % i32(4)
        d, odd = slab_slot(rs, ok, sl, j, sb), (col & i32(4)) != i32(0)
        cf = None if cst is None else cs_ld(cst, sl * i32(32) + odd.select(i32(16), i32(0)), s)  # slab_cs: the quad's four channel factors
        return _widen2(odd.select(fx.Int32(d[2]), fx.Int32(d[0])), odd.select(fx.Int32(d[3]), fx.Int32(d[1])), HALF, _q15_scale(d) if HALF == "q15" else None, cf)

    def vsum2(acc, parts):  # parts = (slot, routing weight[, channel factors]) -> the sums of its two quads, fp32, same order as vsum
        a0, a1 = acc
        for d, wt, *cf in parts:
            if HALF == "q15":  # the routing weight goes into the slot's factor: one multiply per value
                sc = _q15_scale(d) * fx.Float32(fx.Vector(wt)[0])
                if cf:  # slab_cs: ... times the channel's own factor (a power of two: exact; 1.0 = the bits of plain q15)
                    a0, a1 = a0 + _widen2(d[0], d[1], HALF, sc, cf[0][0]), a1 + _widen2(d[2], d[3], HALF, sc, cf[0][1])
                    continue
                a0, a1 = a0 + _widen2(d[0], d[1], HALF, sc), a1 + _widen2(d[2], d[3], HALF, sc)
                continue
            a0 = a0 + _widen2(d[0], d[1], HALF) * wt
            a1 = a1 + _widen2(d[2], d[3], HALF) * wt
        return [a0, a1]

    # ---- ZMoeConfig.slab_cs, the reducers' side.  The weights the sweeps read have 2^-s folded into the scales of W2
    #      (cs_tables), so a slab value is 2^-s x the partial; s = sl + own.  Two tables in the slot's order ([slot][8]):
    #      the LAYER's 2^sl, which a reducer applies once per output value, and the EXPERTS' OWN 2^own
    #      ([expert][slot][8]), which it applies per route.  The header's word says which the weights need (bit 1: the
    #      layer has exponents; bit 0: a row that is not zero has a factor of its own), and a reducer picks ONE of three
    #      copies of its whole share by it, once, behind the flag wait (make_tail): 0, exponents of zero throughout:
    #      plain q15's reducer, instruction for instruction (cx = None below); bit 0 clear: cx = [the layer's table,
    #      None]; bit 0 set: cx = [the layer's table, the experts', ..].  Nothing below asks the header again.
    def cs_ld(cst, off, s):
        """Four of the expert's own factors at byte offset `off` (per lane) of the table row of route s."""
        return fx.Vector(rocdl.raw_ptr_buffer_load(v4f(), cst[0], i32(off), i32(cst[1 + s]), aux=0))

    def cs_slot(cst, slot, s):
        """The part of a vsum2 entry: ((factors of the even quad, of the odd quad),); cst None (the layer's factors
        alone): no part."""
        return () if cst is None else ((cs_ld(cst, slot * i32(32), s), cs_ld(cst, slot * i32(32) + i32(16), s)),)

    def cs_routes(cx, t):
        """Token row t -> cst.  The expert of a route: the direct plans: the token's own id (topk_ids); the sorter plan:
        the expert of the route's sorter tile (sorted_e: the global id).  A route without an expert gets an offset
        beyond the table: its factors load as 0 and its slab loads return 0 as well (the resource of red_routes)."""
        rtr, sorted_e, rmeta, topk_ids, M, nv0, dmode = cx[1:8]
        if dmode:
            rid = rsrc(topk_ids, M * i32(K * 4))
            ev = [bld(rid, (t * i32(K) + i32(s)) * i32(4), T.i32) for s in range(K)]
        else:
            rrm, rse = rsrc(rmeta, M * i32(K * 4)), rsrc(sorted_e, (nv0 // i32(BM)) * i32(4))
            pos = [uni(bld(rrm, (t * i32(K) + i32(s)) * i32(4), T.i32)) for s in range(K)]
            ev = [bld(rse, ((pos[s] >= i32(0)) & (pos[s] < nv0)).select((pos[s] // i32(BM)) * i32(4), i32(OOB)), T.i32) for s in range(K)]
        ev = [uni(v) for v in ev]
        return [rtr] + [((ev[s] >= i32(0)) & (ev[s] < i32(E))).select(ev[s] * i32(H * 4), i32(OOB)) for s in range(K)]

    def cs_batch(qb, qt, t, tid):
        """A batch of the batched path at quad qb: (slot per lane, the even block's quad, the lane is inside the share), as
        the half-precision path makes them."""
        qr = [qb + i32(512 * b) - t * i32(HQ) for b in range(RNH)]
        return ([qr[b] // i32(2) + tid for b in range(RNH)], [qr[b] + (tid // i32(4)) * i32(8) + tid % i32(4) for b in range(RNH)],
                [(qb + i32(512 * b) + (tid // i32(4)) * i32(8)) < qt for b in range(RNH)])

    def cs_tl(rtl, slot):
        """The layer's factors of a batch's two quads per lane: loads issued in front of the batch's slab loads (in
        flight with them: no wait of their own)."""
        return [fx.Vector(bld(rtl, slot[h // 2] * i32(32) + i32(16 * (h % 2)), v4f())) for h in range(2 * RNH)]

    def cs_store(res, tl, ry, t, cq, okh, ymx):
        """The sums of a batch times the layer's channel factors -> y (as the half-precision path stores them) and ymx."""
        for h in range(2 * RNH):
            v = fx.Vector(res[h]) * tl[h]
            y2 = fx.Vector.from_elements([pack_bf16x2(v[0], v[1]), pack_bf16x2(v[2], v[3])], fx.Int32)
            bst(y2, ry, okh[h // 2].select(t * i32(H * 2) + (cq[h // 2] + i32(4 * (h % 2))) * i32(8), i32(OOB)))
            ymx = okh[h // 2].select(_absbits(v, ymx), ymx)
        return ymx

    # ---- reducer rho of R: an equal share of the 64 B lines of y; y = sum over the routes of each token of
    #      routing weight * (sum of the slab rows of the route's tile)
    #      A share is cut into segments at the token rows.  Per segment: the routes of its token (red_routes; with
    #      the token plan, route_direct first), then the sums (red_sum).  Nothing in the routes depends on the
    #      workers, so the routes of the FIRST segment are made before the flag wait: behind the last worker's flag
    #      a reducer only has the slab loads and the y store left (the routes were 3 - 5 microseconds of a tail of
    #      7 - 12, first system).  The tail is specialized per plan (make_tail): with the direct plan the routes come
    #      from the LDS plan and topk_w, and the sorter's tables (rmeta, sorted_ids, the cut table: 24 loads per token
    #      row) are not read at all.
    def red_span(rho, R, M, ra):
        """Reducer rho -> its quads [q, q1) of y (a quad = 4 columns; HQ quads per token row, 8 per 64 B line).
        ra == 0: an equal share of all lines (a share may cross token rows: one segment per row).
        ra != 0: row-aligned: token row t has the reducers [t R // M, (t + 1) R // M), each an equal share of the
        row's lines: every share is ONE segment."""
        QL = M * i32(H // 32)
        ld = QL // R
        lr = QL - ld * R
        l0 = rho * ld + fx.min(rho, lr)
        l1 = l0 + ld + (rho < lr).select(i32(1), i32(0))
        t = ((rho + i32(1)) * M + R - i32(1)) // R - i32(1)
        Md = fx.max(M, i32(1))
        r0 = (t * R) // Md
        nr = fx.max(((t + i32(1)) * R) // Md - r0, i32(1))
        i = rho - r0
        ldr = i32(H // 32) // nr
        lrr = i32(H // 32) - ldr * nr
        a0 = t * i32(H // 32) + i * ldr + fx.min(i, lrr)
        a1 = a0 + ldr + (i < lrr).select(i32(1), i32(0))
        on = ra != i32(0)
        return on.select(a0, l0) * i32(8), on.select(a1, l1) * i32(8)

    @flyc.jit
    def tile_writers(tile, kq, Td, ge):
        """First and last rank that write a tile: its kq slices (aligned grid), else the equal-unit cut (two
        divisions, only then)."""
        wf = tile * kq
        wl = wf + kq - i32(1)
        if kq == i32(0):
            wf = ((tile * i32(U) + i32(1)) * ge - i32(1)) // Td
            wl = ((tile + i32(1)) * i32(U) * ge - i32(1)) // Td
        return wf, wl

    @flyc.jit
    def tile_writers_p(tile, kq, Td, ge, spu):
        """tile_writers of a build with the pass-aligned cut (ZMoeConfig.pcut; direct plan).  A call whose grid is
        aligned (kq != 0) divides nothing, as in the build without the cut; the two divisions of a call that is not
        serve both cuts: by the share of spu units when the call takes the pass-aligned cut (spu != 0), else the
        equal-unit cut."""
        wf = tile * kq
        wl = wf + kq - i32(1)
        if kq == i32(0):
            pc = spu != i32(0)
            dv = pc.select(spu, Td)
            wf = pc.select(tile * i32(U), (tile * i32(U) + i32(1)) * ge - i32(1)) // dv
            wl = pc.select((tile + i32(1)) * i32(U) - i32(1), (tile + i32(1)) * i32(U) * ge - i32(1)) // dv
        return wf, wl

    def red_routes(dmode, L, t, M, nv0, T_, kq, ge, ws, sorted_ids, sorted_w, rmeta, direct, topk_w, rc, tab, two, spu, lvv=None, sb=None):
        """Token row t -> (rows, wts, nwmax): per route the resource over the token's row in the slabs of the tile's
        writers and the routing weight; the most writers of a route.
        dmode (compile time): the direct plan: (tile, row) of a route from the LDS plan (RP), its weight from topk_w.
        Else the sorter plan: the route's sorted position from rmeta, validated by reading sorted_ids back (stale /
        dropped routes fail it), its weight from sorted_w, its writers from the plan's cut table when there is one."""
        Td = fx.max(T_, i32(1))
        if dmode:
            rsw = rsrc(topk_w, M * i32(K * 4))
            wgt = [bld(rsw, (t * i32(K) + i32(s)) * i32(4), T.f32) for s in range(K)]
            rpa = [(direct == i32(2)).select(i32(SC_RP + 4 * s), i32(PL + PL_RP if D1 else 0) + (t * i32(K) + i32(s)) * i32(4)) for s in range(K)]
            rp = [uni(lds_ld(L, rpa[s])) for s in range(K)]
        else:
            rrm, rsid, rsw = rsrc(rmeta, M * i32(K * 4)), rsrc(sorted_ids, nv0 * i32(4)), rsrc(sorted_w, nv0 * i32(4))
            pos = [uni(bld(rrm, (t * i32(K) + i32(s)) * i32(4), T.i32)) for s in range(K)]  # all K slots: issued together
            inr = [(p >= i32(0)) & (p < nv0) for p in pos]
            sid = [bld(rsid, inr[s].select(pos[s] * i32(4), i32(OOB)), T.i32) for s in range(K)]
            wgt = [bld(rsw, inr[s].select(pos[s] * i32(4), i32(OOB)), T.f32) for s in range(K)]
            # the plan's cut table: (first writer, writers) of the route's tile
            if FITS and lvv is not None:  # the route's sub-tile: slot (sorter tile, sub-tile of it) -> (tile, first writer | writers)
                rw_ = [pos[s] % i32(BM) for s in range(K)]
                slot = [(pos[s] // i32(BM)) * (i32(nm) >> lvv) + (rw_[s] >> (lvv + i32(4))) for s in range(K)]
                te2 = [bld(rc, inr[s].select((two + slot[s] * i32(2)) * i32(4), i32(OOB)), T.vec(2, T.i32), AUXF) for s in range(K)]
                ltv = [uni(fx.Vector(v)[0]) for v in te2]
                twv = [fx.Vector(v)[1] for v in te2]
            else:
                twv = [bld(rc, (tab & inr[s]).select((two + pos[s] // i32(BM)) * i32(4), i32(OOB)), T.i32, AUXF) for s in range(K)]
            sid = [uni(v) for v in sid]
            twv = [uni(v) for v in twv]
        rows, nws, wts = [], [], []
        for s in range(K):
            if dmode:
                valid, tile, row = rp[s] >= i32(0), rp[s] & i32(0xFFFF), (rp[s] >> i32(16)) & i32(0x7FFF)
                # A route plan that does not apply (an expert with more than BM rows: only a token that names an
                # expert several times can do that with M <= BM tokens; status 2, the call is recomputed through the
                # sorter) numbers rows beyond the tile.  Such a route must not make a resource: its size
                # nw SB - row SROW would be negative, i.e. unbounded, and the reducers read behind the slab plane
                # (seen without this check: an illegal memory access with such a token at M 16, g 7).
                valid = valid & (row < i32(BM))
            else:
                valid = inr[s] & (sid[s] == (i32(s << 24) | t))
                tile = pos[s] // i32(BM)
                row = pos[s] - tile * i32(BM)
                if FITS and lvv is not None:
                    tile, row = ltv[s], rw_[s] & ((i32(16) << lvv) - i32(1))
            if PCUT and dmode:  # pass-aligned cut (direct plan only: spu = 0 in every sorter-plan call): shares of spu units
                wf, wl = tile_writers_p(tile, kq, Td, ge, spu)
            else:
                wf, wl = tile_writers(tile, kq, Td, ge)
            nw = wl - wf + i32(1)
            if not dmode:  # cut by work: the plan's table
                wf = tab.select(twv[s] & i32((1 << TW_SH) - 1), wf)
                nw = tab.select(twv[s].shrui(i32(TW_SH)), nw)
            nw = valid.select(nw, i32(0))
            # this token's row in the slabs of the tile's writers wf..wl: writer j at byte offset j * SB;
            # the resource ends with the last writer, so j >= nw (and every j of an invalid route) loads 0
            if RQ:  # block-contiguous slab: the row's part of the address is its row block and its place in a record
                rb = blk_row(row)
                if sb is None:
                    rows.append(rsrc(ws + fx.Int64(tile + wf) * fx.Int64(SB) + fx.Int64(rb), valid.select(nw * i32(SB) - rb, i32(0))))
                else:
                    rows.append(rsrc(ws + fx.Int64(tile + wf) * fx.Int64(sb) + fx.Int64(rb), valid.select(nw * sb - rb, i32(0))))
            elif sb is None:
                base = ws + fx.Int64(tile + wf) * fx.Int64(SB) + fx.Int64(row * i32(SROW))
                rows.append(rsrc(base, valid.select(nw * i32(SB) - row * i32(SROW), i32(0))))
            else:  # cfg.fit, sorter plan: the slab stride of the sub-tiles' height
                base = ws + fx.Int64(tile + wf) * fx.Int64(sb) + fx.Int64(row * i32(SROW))
                rows.append(rsrc(base, valid.select(nw * sb - row * i32(SROW), i32(0))))
            nws.append(nw)
            wts.append(fx.Vector.from_elements([valid.select(fx.Float32(wgt[s]), fx.Float32(0.0))] * 4, fx.Float32))
        nwmax = nws[0]
        for s in range(1, K):
            nwmax = fx.max(nwmax, nws[s])
        return rows, wts, nwmax

    @flyc.jit
    def red_sum(L, tid, q, qt, t, rows, wts, nwmax, ry, ymx, yrt, sb=None, cx=None):
        """y[t][quads q .. qt) = the routes' slab rows, summed in a fixed order.  Half-precision slab: -> (ymx, yrt)
        updated: per lane the largest |sum| it stored, as fp32 bits, and whether any of its sums had a route.
        cx (ZMoeConfig.slab_cs; None: plain q15): [the layer's table, the experts' own or None, ..] (see make_tail)."""
        zero = fx.Vector.filled(4, 0.0, fx.Float32)
        nb = qt - q
        if nb <= i32(128):
            # Few quads (small outputs: every workgroup is a reducer): P = 256 // nb lanes per quad, lane
            # (jl, qi) sums the writers jl, jl + P, .. of quad qi; the P partial sums meet in LDS and the
            # lanes jl = 0 add them in a fixed order (cells of the lanes beyond P * nb hold 0).
            P = i32(256) // nb
            jl = tid // nb
            qi = tid - jl * nb
            col = (q - t * i32(HQ) + qi) * i32(4)
            okl = jl < P
            if const_expr(cx is not None):
                # ZMoeConfig.slab_cs, the weights have exponents (make_tail), few quads: the layer's factors of the lane's
                # quad, loaded in front of the slab loads, times the lane's partial sum (powers of two: the sum of the
                # scaled partials IS the scaled sum, bit for bit); cx[1]: the experts' own factors with every route.
                cq_ = col // i32(4)
                tlq = fx.Vector(bld(cx[0], ((cq_ // i32(8)) * i32(4) + cq_ % i32(4)) * i32(32) + ((cq_ & i32(4)) != i32(0)).select(i32(16), i32(0)), v4f()))
                csr = cs_routes(cx, t) if cx[1] is not None else None
                for r_, sta in range(i32(0), (nwmax + P - i32(1)) // P, i32(1), init=[zero]):
                    j = i32(r_) * P + jl
                    res1 = yield [vsum(sta[0] if isinstance(sta, (list, tuple)) else sta, [(slab_quad(rows[s], okl, col // i32(4), j, sb, csr, s), wts[s]) for s in range_constexpr(K)])]
                r1 = fx.Vector(res1[0] if isinstance(res1, (list, tuple)) else res1) * tlq
            else:
                for r_, sta in range(i32(0), (nwmax + P - i32(1)) // P, i32(1), init=[zero]):
                    j = i32(r_) * P + jl
                    res1 = yield [vsum(sta[0] if isinstance(sta, (list, tuple)) else sta, [((slab_quad if HALF else slab_row)(rows[s], okl, col // i32(4) if HALF else col, j, sb), wts[s]) for s in range_constexpr(K)])]
                r1 = res1[0] if isinstance(res1, (list, tuple)) else res1
            lds_st(L, tid * i32(16), r1, 16)
            if tid == i32(0):
                lds_st(L, i32(4096), zero, 16)
            wait_lgkm0()
            bar("r")
            for p_, stb in range(i32(1), P, i32(4), init=[r1]):
                tot = fx.Vector(stb[0] if isinstance(stb, (list, tuple)) else stb)
                for d in range_constexpr(4):
                    cell = tid + (i32(p_) + i32(d)) * nb
                    tot = tot + fx.Vector(lds_ld(L, (cell < i32(256)).select(cell * i32(16), i32(4096)), v4f(), 16))
                res2 = yield [tot]
            r2 = fx.Vector(res2[0] if isinstance(res2, (list, tuple)) else res2)
            y2 = fx.Vector.from_elements([pack_bf16x2(r2[0], r2[1]), pack_bf16x2(r2[2], r2[3])], fx.Int32)
            bst(y2, ry, (tid < nb).select(t * i32(H * 2) + col * i32(2), i32(OOB)))
            if const_expr(HALF is not None):
                ymx = (tid < nb).select(_absbits(r2, ymx), ymx)
                yrt = yrt | ((tid < nb) & (nwmax > i32(0))).select(i32(1), i32(0))
            wait_lgkm0()
            bar("r")  # the next segment reuses the LDS cells
        else:
            if const_expr(cx is not None):
                # ZMoeConfig.slab_cs, the weights have exponents (make_tail): the half-precision path below with the sums
                # times the layer's factors (loaded in front of the batch's slab loads) in front of the store; cx[1]: the
                # experts' own factors per route (cs_routes) inside the loop.
                cst = cs_routes(cx, t) if cx[1] is not None else None
                for qb_ in range(q, qt, i32(512 * RNH)):
                    slot, cq, okh = cs_batch(i32(qb_), qt, t, tid)
                    tl = cs_tl(cx[0], slot)
                    for j_, sta in range(i32(0), nwmax, i32(1), init=[zero] * (2 * RNH)):
                        lds = [[(slab_slot(rows[s], okh[b], slot[b], i32(j_), sb), wts[s]) + cs_slot(cst, slot[b], s) for s in range_constexpr(K)] for b in range_constexpr(RNH)]
                        res = yield [a_ for b in range_constexpr(RNH) for a_ in vsum2([sta[2 * b], sta[2 * b + 1]], lds[b])]
                    ymx = cs_store(res, tl, ry, t, cq, okh, ymx)
                    yrt = yrt | (okh[0] & (nwmax > i32(0))).select(i32(1), i32(0))
            elif const_expr(HALF is not None):
                # 256 slots = 512 quads per round: lane tid loads slot (pair tid // 4, q4 = tid % 4) = the quads q4 and
                # 4 + q4 of the pair's 8 (a 64 B line of y: the shares and the rows end on pair boundaries)
                for qb_ in range(q, qt, i32(512 * RNH)):  # RNH batches of 256 slots in flight together
                    qr = [i32(qb_) + i32(512 * b) - t * i32(HQ) for b in range_constexpr(RNH)]
                    slot = [qr[b] // i32(2) + tid for b in range_constexpr(RNH)]
                    cq = [qr[b] + (tid // i32(4)) * i32(8) + tid % i32(4) for b in range_constexpr(RNH)]  # the even block's quad
                    okh = [(i32(qb_) + i32(512 * b) + (tid // i32(4)) * i32(8)) < qt for b in range_constexpr(RNH)]
                    # one round per writer index, summed in fp32 in a fixed order: writer index, then slot
                    for j_, sta in range(i32(0), nwmax, i32(1), init=[zero] * (2 * RNH)):
                        lds = [[(slab_slot(rows[s], okh[b], slot[b], i32(j_), sb), wts[s]) for s in range_constexpr(K)] for b in range_constexpr(RNH)]
                        res = yield [a_ for b in range_constexpr(RNH) for a_ in vsum2([sta[2 * b], sta[2 * b + 1]], lds[b])]
                    for h in range_constexpr(2 * RNH):
                        y2 = fx.Vector.from_elements([pack_bf16x2(res[h][0], res[h][1]), pack_bf16x2(res[h][2], res[h][3])], fx.Int32)
                        bst(y2, ry, okh[h // 2].select(t * i32(H * 2) + (cq[h // 2] + i32(4 * (h % 2))) * i32(8), i32(OOB)))
                        ymx = okh[h // 2].select(_absbits(res[h], ymx), ymx)
                    yrt = yrt | (okh[0] & (nwmax > i32(0))).select(i32(1), i32(0))
            else:
                for qb_ in range(q, qt, i32(256 * RNB)):  # RNB batches of <= 256 quads in flight together
                    cols = [(i32(qb_) + i32(256 * h) - t * i32(HQ) + tid) * i32(4) for h in range_constexpr(RNB)]
                    oks = [(i32(qb_) + i32(256 * h) + tid) < qt for h in range_constexpr(RNB)]
                    # one round per writer index: the slab row of every route that has such a writer (an out-of-range
                    # load costs as much pipe time as a real one: none for the common single-writer tile).  Summed in
                    # a fixed order (independent of arrival): writer index, then slot.
                    for j_, sta in range(i32(0), nwmax, i32(1), init=[zero] * RNB):
                        j = i32(j_)
                        parts = [[(slab_row(rows[s], oks[h], cols[h], j, sb), wts[s]) for s in range_constexpr(K)] for h in range_constexpr(RNB)]
                        res = yield [vsum(sta[h], parts[h]) for h in range_constexpr(RNB)]
                    for h in range_constexpr(RNB):
                        y2 = fx.Vector.from_elements([pack_bf16x2(res[h][0], res[h][1]), pack_bf16x2(res[h][2], res[h][3])], fx.Int32)
                        bst(y2, ry, oks[h].select(t * i32(H * 2) + cols[h] * i32(2), i32(OOB)))
        return ymx, yrt

    def make_tail(dmode):
        @flyc.jit
        def reduce_share(L, tid, q, q1, rows0, wts0, nwmax0, M, nv0, T_, kq, ge, sorted_ids, sorted_w, rmeta, ws, y, direct, topk_w, topk_ids, rtb, rc, tab, two, spu, rflags, lvv=None, sb=None, cx=None):
            """Quads [q, q1) of y.  rows0, wts0, nwmax0: the routes of the first segment, made before the flag wait.
            cx (ZMoeConfig.slab_cs; None: plain q15): the channel factors' tables (see tail, cs_routes)."""
            ry = rsrc(y, M * i32(H * 2))
            t = q // i32(HQ)
            qt = fx.min(q1, (t + i32(1)) * i32(HQ))
            ymx, yrt = red_sum(L, tid, q, qt, t, rows0, wts0, nwmax0, ry, i32(0), i32(0), sb, cx)
            q = qt
            while q < q1:  # the further token rows of a share that crosses rows
                t = q // i32(HQ)
                qt = fx.min(q1, (t + i32(1)) * i32(HQ))
                if const_expr(dmode and D2):
                    if direct == i32(2):
                        route_direct(L, tid, t, M, topk_ids, rtb)
                rows, wts, nwmax = red_routes(dmode, L, t, M, nv0, T_, kq, ge, ws, sorted_ids, sorted_w, rmeta, direct, topk_w, rc, tab, two, spu, lvv, sb)
                ymx, yrt = red_sum(L, tid, q, qt, t, rows, wts, nwmax, ry, ymx, yrt, sb, cx)
                q = qt
            if const_expr(HALF is not None):
                # Range check of the half-precision slab, on the fp32 sums of this reducer's share:
                #   a sum that is not finite: a partial beyond the format's largest value became an infinity (inf + x = inf,
                #     inf - inf = NaN, 0 inf = NaN: none can hide), or the result itself is not finite;
                #   f16 only: the share has routes and its largest |sum| is below 2^-10: the partials are near or below the
                #     smallest normal f16 (6.1e-5), where the format keeps an absolute step of 6e-8 instead of 11 bits
                #     (all the way to sums of exactly 0 for partials below 3e-8).
                # Either sets status 8: ZMoe.finish() recomputes the call with fp32 partials.  No silent loss of range.
                # "any lane" through LDS (as the flag wait's poll word): [0] a sum with a route, [1] one of at least 2^-10,
                # [2] one that is not finite
                if tid == i32(0):
                    lds_st(L, i32(0), fx.Vector.filled(4, 0, fx.Int32), 16)
                wait_lgkm0()
                bar("r")
                if yrt != i32(0):
                    lds_st(L, i32(0), i32(1))
                if ymx >= i32(SLAB_LOW):
                    lds_st(L, i32(4), i32(1))
                if ymx >= i32(SLAB_INF):
                    lds_st(L, i32(8), i32(1))
                wait_lgkm0()
                bar("r")
                seen = fx.Vector(lds_ld(L, i32(0), v4i(), 16))
                out = uni(seen[2]) != i32(0)
                if const_expr(HALF == "f16"):
                    out = out | ((uni(seen[0]) != i32(0)) & (uni(seen[1]) == i32(0)))
                bst(i32(8), rflags, (out & (tid == i32(0))).select(i32(0), i32(OOB)), AUXF)

        @flyc.jit
        def tail(L, tid, bid, rkt, rho, R, M, nv0, T_, kq, ge, bad, tab, spu, sorted_ids, sorted_w, rmeta, ws, y, direct, topk_w, topk_ids, rtb, cuts, rflags, epoch, cx=None):
            """A reducer behind its own work: the routes of its first token row, the flag wait, the sums.
            cx (ZMoeConfig.slab_cs): [the address of the tables, sorted_e]."""
            # The table's resource is made again here, from the grid read back from its header (= g): kept from
            # the start of the workgroup it would stay in scalar registers through the whole work phase.
            if const_expr(bool(PCUT) and dmode):  # pass-aligned cut: the share of the call that takes it comes in kq, negative (see the schedule)
                spu = fx.max(i32(0) - kq, i32(0))
                kq = fx.max(kq, i32(0))
            two = i32(0)
            rc = None
            lvv, sb = None, None
            if const_expr(not dmode and FITS):
                # cfg.fit: the sub-tile table (slot -> tile, writers) is read also when the grid rule aligned the pieces
                # (no cut table); header words 1, 2 = the grid | flags, level << 4, tiles << 8
                h2 = fx.Vector(bld(rsrc(cuts, 32), i32(4), T.vec(2, T.i32), AUXF))
                gp = uni(h2[0])
                two = i32(cut_tw(0)) + gp
                rc = rsrc(cuts, (two + gp + (nv0 // i32(BM)) * i32(2 * nm + 1)) * i32(4))
                lvv = (uni(h2[1]) >> i32(4)) & i32(15)
                sb = i32(SB) >> (i32(LVT) - lvv)  # slab stride: the sub-tiles' height
            if const_expr(not dmode and not FITS):
                gp = uni(fx.Vector(bld(rsrc(cuts, 32), tab.select(i32(0), i32(OOB)), T.vec(2, T.i32), AUXF))[1])
                two = i32(cut_tw(0)) + gp
                rc = rsrc(cuts, (two + T_ // i32(U)) * i32(4))
            # Row-aligned shares when they cannot change a bit of y: in the few-quad sum (shares of <= 128 quads)
            # the result does not depend on the share's size as long as every writer of a tile has a lane group of
            # its own (P = 256 // quads >= the most writers a tile can have), under both divisions of the lines.
            # (A share that crosses a row makes its routes twice: 4 of a tail's 10 microseconds at M = 4, first system.)
            Td = fx.max(T_, i32(1))
            Md = fx.max(M, i32(1))
            lmax = (M * i32(H // 32) + R - i32(1)) // R  # lines of the largest share: equal shares of all lines ..
            lrow = (i32(H // 32) + R // Md - i32(1)) // fx.max(R // Md, i32(1))  # .. and row-aligned
            lmx = fx.max(lmax, lrow)
            if const_expr(bool(PCUT) and dmode):  # pass-aligned cut (direct plan): ONE division, as in the build without it: a share of spu units (spu != 0: kq = 0), else the equal-unit cut
                wmax = (kq != i32(0)).select(kq, (spu != i32(0)).select(i32(U) + spu - i32(1), i32(U) * ge + Td - i32(1)) // (spu != i32(0)).select(spu, Td) + i32(1))
            else:
                wmax = (kq != i32(0)).select(kq, (i32(U) * ge + Td - i32(1)) // Td + i32(1))  # writers of a tile, at most
            ra = ((M <= R) & (lmx <= i32(16)) & (i32(32) // lmx >= wmax) & (tab.select(i32(1), i32(0)) == i32(0))).select(i32(1), i32(0))
            q0, q1 = red_span(rho, R, M, ra)
            t0 = q0 // i32(HQ)
            if const_expr(dmode and D2):
                if direct == i32(2):
                    route_direct(L, tid, t0, M, topk_ids, rtb)
            rows0, wts0, nwmax0 = red_routes(dmode, L, t0, M, nv0, T_, kq, ge, ws, sorted_ids, sorted_w, rmeta, direct, topk_w, rc, tab, two, spu, lvv, sb)
            if const_expr(CS):  # the word of the channel factors' header: read here, in front of the flag wait
                csw = uni(bld(rsrc(cx[0], i32(CSH)), 0, T.i32))
            pend = wait_workers(L, tid, (bad == i32(0)).select(ge, i32(0)), rflags, epoch)
            kstamp(rkt, bid, tid, T_WAIT_END)
            if (pend == i32(0)) & (bad == i32(0)):
                if const_expr(CS):
                    # ZMoeConfig.slab_cs: ONE of three copies of the share, by the header's word (wave-uniform).  The whole
                    # share and not a branch per segment: with the three loops inside red_sum the flag cost 0.6 - 1.8 % at
                    # M 19 - 48 decode on weights of one scale, whatever its path of small shares loaded (measured on
                    # systems A and B).
                    #   0            exponents of zero throughout: plain q15's reducer, instruction for instruction;
                    #   bit 0 clear  the layer's factors alone: the same loops, the sums times the layer's factors;
                    #   bit 0 set    a row has factors of its own: the loops with them per route (cs_routes), then the same.
                    if csw == i32(0):
                        reduce_share(L, tid, q0, q1, rows0, wts0, nwmax0, M, nv0, T_, kq, ge, sorted_ids, sorted_w, rmeta, ws, y, direct, topk_w, topk_ids, rtb, rc, tab, two, spu, rflags, lvv, sb)
                    else:
                        rtl = rsrc(cx[0] + fx.Int64(CSH), i32(4 * H))
                        if (csw & i32(1)) != i32(0):
                            cxs = [rtl, rsrc(cx[0] + fx.Int64(CSH + 4 * H), i32(4 * E * H)), cx[1], rmeta, topk_ids, M, nv0, dmode]
                            reduce_share(L, tid, q0, q1, rows0, wts0, nwmax0, M, nv0, T_, kq, ge, sorted_ids, sorted_w, rmeta, ws, y, direct, topk_w, topk_ids, rtb, rc, tab, two, spu, rflags, lvv, sb, cxs)
                        else:
                            reduce_share(L, tid, q0, q1, rows0, wts0, nwmax0, M, nv0, T_, kq, ge, sorted_ids, sorted_w, rmeta, ws, y, direct, topk_w, topk_ids, rtb, rc, tab, two, spu, rflags, lvv, sb, [rtl, None])
                else:
                    reduce_share(L, tid, q0, q1, rows0, wts0, nwmax0, M, nv0, T_, kq, ge, sorted_ids, sorted_w, rmeta, ws, y, direct, topk_w, topk_ids, rtb, rc, tab, two, spu, rflags, lvv, sb)
            else:
                bst(bad * i32(3) + i32(1), rflags, (tid == i32(0)).select(i32(0), i32(OOB)), AUXF)  # status: 1 deadline, 4 no cut table for this grid

        return tail

    # ---- column-frontier reduction (ZMoeConfig.frontier)
    @flyc.jit
    def red_big(tid, q, qt, t, rows, wts, nwmax, ry):
        """y[t][quads q .. qt): the batched sum of red_sum (its path for more than 128 quads), instruction for
        instruction, for ANY range of a row: per output quad the same loads and the same adds in the same order
        (writer index, then slot), so the bits do not depend on how a row is cut into ranges."""
        zero = fx.Vector.filled(4, 0.0, fx.Float32)
        for qb_ in range(q, qt, i32(256 * RNB)):
            cols = [(i32(qb_) + i32(256 * h) - t * i32(HQ) + tid) * i32(4) for h in range_constexpr(RNB)]
            oks = [(i32(qb_) + i32(256 * h) + tid) < qt for h in range_constexpr(RNB)]
            for j_, sta in range(i32(0), nwmax, i32(1), init=[zero] * RNB):
                j = i32(j_)
                parts = [[(slab_row(rows[s], oks[h], cols[h], j), wts[s]) for s in range_constexpr(K)] for h in range_constexpr(RNB)]
                res = yield [vsum(sta[h], parts[h]) for h in range_constexpr(RNB)]
            for h in range_constexpr(RNB):
                y2 = fx.Vector.from_elements([pack_bf16x2(res[h][0], res[h][1]), pack_bf16x2(res[h][2], res[h][3])], fx.Int32)
                bst(y2, ry, oks[h].select(t * i32(H * 2) + cols[h] * i32(2), i32(OOB)))

    def la_loads(tid, qb, j, t, qt, rows):
        """The slab loads of (batch at quad qb, writer index j) of red_big_la: RNB x K, lanes beyond qt load nothing."""
        cs = [(qb + i32(256 * h) - t * i32(HQ) + tid) * i32(4) for h in range(RNB)]
        ok = [(qb + i32(256 * h) + tid) < qt for h in range(RNB)]
        return [slab_row(rows[s], ok[h], cs[h], j) for h in range(RNB) for s in range(K)]

    @flyc.jit
    def red_big_la(tid, q, qt, t, rows, wts, nwmax, ry):
        """red_big for the block-contiguous slab (cfg.slab_blk next to cfg.frontier):
        per output quad the same loads and the same adds in the same order (writer index, then slot: the same bits),
        with the loads ONE ITERATION AHEAD.  The iterations of red_big's two loops (batch of RNB x 256 quads, writer
        index) are one loop here; an iteration first issues the loads of the NEXT one (the next writer index of the
        batch, or writer index 0 of the next batch), then sums the loads the iteration before it issued and, behind
        the last writer index of a batch, stores the batch.  A frontier reducer reads while few CUs read: 128 B
        records 2 KiB apart then cost 1.35 - 2.3 x a contiguous KiB without the look-ahead and 0.95 - 0.99 x with it
        (measured, first system).  No writers at all (nwmax = 0): one iteration per batch, whose loads return 0 and
        whose weights are 0: y = +0, as red_big stores it."""
        zero = fx.Vector.filled(4, 0.0, fx.Float32)
        nw1 = fx.max(nwmax, i32(1))
        first = la_loads(tid, q, i32(0), t, qt, rows)
        nit = ((qt - q + i32(256 * RNB - 1)) // i32(256 * RNB)) * nw1
        for it_, sta in range(i32(0), nit, i32(1), init=[zero] * RNB + first + [q, i32(0)]):
            acc, cur = [sta[h] for h in range_constexpr(RNB)], [sta[RNB + i] for i in range_constexpr(RNB * K)]
            qb, j = i32(sta[RNB + RNB * K]), i32(sta[RNB + RNB * K + 1])
            last = (j + i32(1)) >= nw1  # the batch is complete behind this iteration
            qn, jn = last.select(qb + i32(256 * RNB), qb), last.select(i32(0), j + i32(1))
            nxt = la_loads(tid, qn, jn, t, qt, rows)  # one iteration ahead: in flight while this iteration sums and stores
            cols = [(qb + i32(256 * h) - t * i32(HQ) + tid) * i32(4) for h in range_constexpr(RNB)]
            oks = [(qb + i32(256 * h) + tid) < qt for h in range_constexpr(RNB)]
            out = []
            for h in range_constexpr(RNB):
                r_ = fx.Vector(vsum(acc[h], [(cur[h * K + s], wts[s]) for s in range_constexpr(K)]))
                y2 = fx.Vector.from_elements([pack_bf16x2(r_[0], r_[1]), pack_bf16x2(r_[2], r_[3])], fx.Int32)
                bst(y2, ry, (oks[h] & last).select(t * i32(H * 2) + cols[h] * i32(2), i32(OOB)))
                # the next batch starts from +0, as the loop over the writer indices of red_big does
                out.append(fx.Vector.from_elements([last.select(fx.Float32(0.0), fx.Float32(r_[i])) for i in range_constexpr(4)], fx.Float32))
            res = yield out + nxt + [qn, jn]

    red_big_f = red_big_la if RQ else red_big

    @flyc.jit
    def fmin(L, tid, cv):
        """The minimum of a per-lane value over the 256 lanes of the workgroup, through LDS (a cell per lane -> 16
        group minima -> one value): two barriers.  -> wave-uniform."""
        lds_st(L + i32(FR_PCA) + tid * i32(4), 0, cv)
        wait_lgkm0()
        bar("r")
        g16 = tid % i32(16)
        m = i32(BIG)
        for k in range_constexpr(4):
            v_ = fx.Vector(lds_ld(L + i32(FR_PCA) + g16 * i32(64), k * 16, v4i(), 16))
            for i in range_constexpr(4):
                m = fx.min(m, i32(v_[i]))
        lds_st((tid < i32(16)).select(L + i32(FR_PCB) + tid * i32(4), L + i32(FR_PCB + 64)), 0, m)
        wait_lgkm0()
        bar("r")  # (every wavefront has read the lane cells: the next poll may overwrite them)
        m2 = i32(BIG)
        for k in range_constexpr(4):
            v_ = fx.Vector(lds_ld(L + i32(FR_PCB), k * 16, v4i(), 16))
            for i in range_constexpr(4):
                m2 = fx.min(m2, i32(v_[i]))
        return uni(m2)

    def fr_entry(L, r, s):
        """The cached route (row r of the block, slot s) -> (resource over the token's row in its writers' slabs, weight, writers)."""
        e0 = fx.Vector(lds_ld(L + i32(FR_CACHE) + (r * i32(K) + i32(s)) * i32(FR_ENT), 0, v4i(), 16))
        hi = uni(e0[1])
        base = (fx.Int64(hi & i32(0xFFFF)) << 32) | (fx.Int64(uni(e0[0])) & fx.Int64(0xFFFFFFFF))
        wt = uni(e0[3]).bitcast(fx.Float32)
        return rsrc(base, uni(e0[2])), fx.Vector.from_elements([wt] * 4, fx.Float32), hi.shrui(i32(16))

    def fr_store(ea, base, size, wsc, slab0, nw):
        """A route into its cache entry at LDS address ea: the writers ride in the free upper half of the address' high dword."""
        lds_st(ea, 0, fx.Vector.from_elements([fx.Int32(base & fx.Int64(0xFFFFFFFF)), (fx.Int32(base >> 32) & i32(0xFFFF)) | (nw << i32(16)), size, wsc.bitcast(fx.Int32)], fx.Int32), 16)
        lds_st(ea, 16, fx.Vector.from_elements([slab0, nw, i32(0), i32(0)], fx.Int32), 16)

    def make_tail_f():
        @flyc.jit
        def tail_f(L, tid, bid, rkt, rho, R, M, nv0, T_, kq, ge, bad, tab, spu, sorted_ids, sorted_w, rmeta, ws, y, direct, topk_w, topk_ids, rtb, cuts, rflags, epoch, flags, pcap, g):
            """A reducer behind its own work, on the column frontier (sorter plan): per block of token rows of its share
            the routes (once, into LDS), then poll the progress words of the block's writers and sum what is stored."""
            gp = uni(fx.Vector(bld(rsrc(cuts, 32), tab.select(i32(0), i32(OOB)), T.vec(2, T.i32), AUXF))[1])
            two = i32(cut_tw(0)) + gp
            rc = rsrc(cuts, (two + T_ // i32(U)) * i32(4))
            Td = fx.max(T_, i32(1))
            Md = fx.max(M, i32(1))
            lmax = (M * i32(H // 32) + R - i32(1)) // R  # (the share rule of `tail`, unchanged)
            lrow = (i32(H // 32) + R // Md - i32(1)) // fx.max(R // Md, i32(1))
            lmx = fx.max(lmax, lrow)
            wmax = (kq != i32(0)).select(kq, (i32(U) * ge + Td - i32(1)) // Td + i32(1))  # (no pass-aligned cut on the sorter plan: spu = 0)
            ra = ((M <= R) & (lmx <= i32(16)) & (i32(32) // lmx >= wmax) & (tab.select(i32(1), i32(0)) == i32(0))).select(i32(1), i32(0))
            q0, q1 = red_span(rho, R, M, ra)
            rpr = rsrc(flags, (pcap + T_ // i32(U) + g + i32(2)) * i32(FLAG_STRIDE))  # the flag lines and the progress lines behind them
            ry = rsrc(y, M * i32(H * 2))
            dl = i32(0)  # 1: deadline
            q = q0
            tw0 = now()
            idle = fx.Int64(0)  # ktime build: ticks spent in polls that found nothing new
            first = i32(1)
            r = i32(0)
            while (q < q1) & (dl == i32(0)) & (bad == i32(0)):
                tb = q // i32(HQ)  # the block: rows tb ..+nrow, quads [q, qe) of y
                nrow = fx.min(i32(NRB), (q1 - i32(1)) // i32(HQ) - tb + i32(1))
                qe = fx.min(q1, (tb + nrow) * i32(HQ))
                # the routes of the block's rows (nothing in them depends on the workers) -> LDS
                # ALL routes of the block at once, a lane per (row, slot): the arithmetic of red_routes (sorter plan)
                # per lane: two load round trips per block instead of two per row (measured: 1.9 microseconds per row)
                pr = tid // i32(K)
                ps = tid - pr * i32(K)
                tl = tb + pr
                okp = tid < nrow * i32(K)
                rrm, rsid, rsw = rsrc(rmeta, M * i32(K * 4)), rsrc(sorted_ids, nv0 * i32(4)), rsrc(sorted_w, nv0 * i32(4))
                pos = i32(bld(rrm, okp.select((tl * i32(K) + ps) * i32(4), i32(OOB)), T.i32))
                inr = okp & (pos >= i32(0)) & (pos < nv0)
                sidv = i32(bld(rsid, inr.select(pos * i32(4), i32(OOB)), T.i32))
                wgv = bld(rsw, inr.select(pos * i32(4), i32(OOB)), T.f32)
                twv = i32(bld(rc, (tab & inr).select((two + pos // i32(BM)) * i32(4), i32(OOB)), T.i32, AUXF))
                valid = inr & (sidv == ((ps << i32(24)) | tl))
                tile = pos // i32(BM)
                row = pos - tile * i32(BM)
                wf, wl = tile_writers(tile, kq, Td, ge)
                nw = wl - wf + i32(1)
                wf = tab.select(twv & i32((1 << TW_SH) - 1), wf)  # cut by work: the plan's table
                nw = tab.select(twv.shrui(i32(TW_SH)), nw)
                nw = valid.select(nw, i32(0))
                # the row's part of the address: its place in the row-major slab, or (cfg.slab_blk) its row block and
                # its place in a record, as red_routes has it
                if const_expr(RQ):
                    rb = blk_row(row)
                    base = ws + fx.Int64(tile + wf) * fx.Int64(SB) + fx.Int64(rb)
                    fr_store(L + i32(FR_CACHE) + tid * i32(FR_ENT), base, valid.select(nw * i32(SB) - rb, i32(0)), valid.select(fx.Float32(wgv), fx.Float32(0.0)), tile + wf, nw)
                else:
                    base = ws + fx.Int64(tile + wf) * fx.Int64(SB) + fx.Int64(row * i32(SROW))
                    fr_store(L + i32(FR_CACHE) + tid * i32(FR_ENT), base, valid.select(nw * i32(SB) - row * i32(SROW), i32(0)), valid.select(fx.Float32(wgv), fx.Float32(0.0)), tile + wf, nw)
                wm = i32(0) - fmin(L, tid, i32(0) - nw)  # the most writers of a route of the block (its barriers also publish the entries)
                done = i32(0)  # quads of every row of the block that are summed (0 .. HQ)
                while (done < i32(HQ)) & (dl == i32(0)):
                    tp0 = now()
                    # lane = (row of the block, slot); one round per writer index
                    ent = fx.Vector(lds_ld(L + i32(FR_CACHE + 16) + tid * i32(FR_ENT), 0, v4i(), 16))
                    slab0v, nwv = i32(ent[0]), i32(ent[1])
                    okp = tid < nrow * i32(K)
                    cm = i32(FULLG)
                    j = i32(0)
                    while j < wm:
                        okj = okp & (j < nwv)
                        wv = i32(bld(rpr, okj.select((pcap + i32(1) + slab0v + j) * i32(FLAG_STRIDE), i32(OOB)), T.i32, AUXF))
                        c = (wv.shrui(i32(PB)) == epoch).select(wv & i32((1 << PB) - 1), i32(0))
                        cm = fx.min(cm, okj.select(c, i32(FULLG)))
                        j = j + i32(1)
                    # the deadline goes through the same exchange (-1 from a wavefront whose clock is past it), so that the
                    # four wavefronts leave the loop together (the loop holds barriers); the clock read also keeps the
                    # poll loads inside the loop (see wait_workers)
                    fm = fmin(L, tid, ((now() - tw0) < fx.Int64(DEADLINE)).select(cm, i32(-1)))
                    dl = (fm < i32(0)).select(i32(1), i32(0))
                    f = fx.max(fm, i32(0)) * i32(16)  # quads below the frontier of the block's writers
                    if f > done:
                        if const_expr(cfg.ktime):
                            if first != i32(0):
                                kstamp(rkt, bid, tid, T_WAIT_END)  # the first columns of the share are there
                        first = i32(0)
                        r = i32(0)
                        while r < nrow:
                            t = tb + r
                            sa = fx.max(q, t * i32(HQ))  # the row's quads of this share
                            sb_ = fx.min(qe, (t + i32(1)) * i32(HQ))
                            lo = fx.max(sa, t * i32(HQ) + done)
                            hi = fx.min(sb_, t * i32(HQ) + f)
                            # a row's part of at most 128 quads is summed by red_sum's few-quad path, as in `tail`:
                            # once, when the frontier has passed its end
                            small = (sb_ - sa) <= i32(128)
                            gob = (small.select(i32(1), i32(0)) == i32(0)) & (lo < hi)
                            gos = small & ((t * i32(HQ) + done) < sb_) & ((t * i32(HQ) + f) >= sb_)
                            if gob | gos:
                                rws, wts2 = [], []
                                nwm = i32(0)
                                for s_ in range_constexpr(K):
                                    rs_, wt_, nw_ = fr_entry(L, r, s_)
                                    rws.append(rs_)
                                    wts2.append(wt_)
                                    nwm = fx.max(nwm, nw_)
                                if const_expr("fthr" in XDBG):
                                    tr0 = now()
                                if gob:
                                    red_big_f(tid, lo, hi, t, rws, wts2, nwm, ry)
                                else:
                                    red_sum(L, tid, sa, sb_, t, rws, wts2, nwm, ry, i32(0), i32(0))
                                if const_expr("fthr" in XDBG):
                                    # debug build: reads at half duty while a writer of the block still works
                                    # (the frontier is not at the end): sleep as long as the row's sums took
                                    tr1 = now()
                                    while (f < i32(HQ)) & ((now() - tr1) < (tr1 - tr0)):
                                        rocdl.s_sleep(1)
                            r = r + i32(1)
                        done = f
                    else:
                        rocdl.s_sleep(FNAP)
                        if const_expr(cfg.ktime):
                            idle = idle + (now() - tp0)
                wait_lgkm0()
                bar("r")  # every wavefront is done with the block's routes before the next block's are written
                q = qe
            if const_expr(cfg.ktime):
                ktime.put(rkt, bid, tid, ktime.T_AUX1, idle)
            if (dl != i32(0)) | (bad != i32(0)):
                bst(bad * i32(3) + i32(1), rflags, (tid == i32(0)).select(i32(0), i32(OOB)), AUXF)  # status: 1 deadline, 4 no cut table for this grid

        return tail_f

    tail_s = make_tail(False)
    tail_d = make_tail(True) if DIRECT else None
    tailf_s = make_tail_f() if FRONT else None

    def chain_norm(k, uc, m1, h0, h2):
        """Chain seams, the stage machine of a workgroup: skip the stages that hold nothing (stage 1: units [uc, m1))."""
        for _ in range(3):
            e = ((k == i32(0)) & (h0 == i32(0))) | ((k == i32(1)) & (uc >= m1)) | ((k == i32(2)) & (h2 == i32(0)))
            k = e.select(k + i32(1), k)
        return k, uc

    Shared = fx.struct(type("Shared", (), {"__annotations__": {"buf": fx.Array[fx.Int8, LDS_ALL, 16]}}))

    def zmoe(
        x: fx.Int64,
        w1: fx.Int64,
        s1: fx.Int64,  # E8M0 scales of w1 / w2 (fp4 weights only)
        w2: fx.Int64,
        s2: fx.Int64,
        sorted_ids: fx.Int64,
        sorted_w: fx.Int64,
        sorted_e: fx.Int64,
        num_valid: fx.Int64,
        rmeta: fx.Int64,
        ws: fx.Int64,
        hs: fx.Int64,
        flags: fx.Int64,
        y: fx.Int64,
        dbg: fx.Int64,  # debug builds only: timestamp records (cfg.ktime) or h dump (cfg.dump_h)
        M: fx.Int32,
        epoch: fx.Int32,
        hcap: fx.Int32,  # worker slots per XCD in hs
        topk_ids: fx.Int64,  # direct plan only (direct = 1: route plan, 2: token plan): i32 [M, K], f32 [M, K]
        topk_w: fx.Int64,
        direct: fx.Int32,
        auto: fx.Int32,  # != 0: the kernel picks the workgroups that work (grid rule); 0: all of the grid
        ps: fx.Int64,  # direct plan only: PLAN_SLOT bytes per (XCD, launch id < pcap)
        pcap: fx.Int32,
    ):
        lds = fx.SharedAllocator().allocate(Shared).peek()
        L = fx.Int32(fx.ptrtoint(lds.buf.ptr))  # a constant for the compiler
        tid = fx.Int32(gpu.thread_id("x"))
        g = i32(gpu.grid_dim.x)
        bid = fx.Int32(gpu.block_id("x"))
        cuts = num_valid + fx.Int64(CUT_OFF)  # the plan kernel's cut table: behind the sorter's row count (one buffer, one argument)
        rkt = ktime.rec_rsrc(dbg, i32(1 << 22) if KPASS else g) if cfg.ktime else None  # (kpass: the piece records lie behind the g workgroup records)
        kstamp(rkt, bid, tid, ktime.T_START)
        if const_expr(BALFB):  # busy time of this workgroup: the clock at its entry (low word)
            tb0 = uni(fx.Int32(now() & fx.Int64(0xFFFFFFFF)))

        # schedule: closed form from the workgroup id
        nv0 = uni(bld(rsrc(num_valid, 8), 0, T.i32))  # padded sorted rows
        T_ = (nv0 // i32(BM)) * i32(U)
        perr = i32(0)
        rtb = None
        if const_expr(DIRECT):
            # the workgroup's plan table: slot (physical XCD, launch id), as the h scratch (written and read by this
            # workgroup only, its lines only ever touched from one XCD)
            rtb = rsrc(ps + fx.Int64((uni(xcc_id()) % i32(cfg.XCDS)) * pcap + bid) * fx.Int64(PLAN_SLOT), i32(PLAN_SLOT))
            rmk = rsrc(ps + fx.Int64(pcap * i32(cfg.XCDS)) * fx.Int64(PLAN_SLOT), i32(MW * 4))  # the expert mask bits
            pd = i32(0)
            if const_expr(D1):
                if direct == i32(1):
                    pd = plan_routes(L, tid, M, topk_ids, rmk)
            if const_expr(D2):
                if direct == i32(2):
                    pd = plan_tokens(L, tid, M, topk_ids, rtb, rmk, g)
            dm = direct != i32(0)
            nv0 = dm.select(i32(0), nv0)
            T_ = dm.select((pd & i32(0xFFFF)) * i32(U), T_)
            perr = pd >> i32(16)
        rcf, lvv, tlt, sbv, hbv = None, None, None, None, None
        if const_expr(FITS):  # the plan tail's tiles: header word 2 = flags | level << 4 | tiles << 8
            ntt = nv0 // i32(BM)
            rcf = rsrc(cuts, (i32(cut_tw(1)) + g + g + ntt * i32(2 * nm + 1)) * i32(4))
            hf = uni(bld(rcf, (direct == i32(0)).select(i32(8), i32(OOB)), T.i32, AUXF))
            lvv = (hf >> i32(4)) & i32(15)
            tlt = i32(cut_tw(1)) + g - i32(1) + ntt * (i32(nm) >> lvv) * i32(2)  # the sub-tile table (piece)
            sbv = (direct != i32(0)).select(i32(SB), i32(SB) >> (i32(LVT) - lvv))  # slab stride: the tiles' height
            hbv = (direct != i32(0)).select(i32(cfg.h_bytes), i32(cfg.h_bytes) >> (i32(LVT) - lvv))  # ... and the h scratch slots'
            if const_expr(HK):  # K32-major h scratch: a K32 group is BM rows whatever the tile's height: slots of the build's height
                hbv = i32(cfg.h_bytes)
            T_ = (direct != i32(0)).select(T_, (hf >> i32(8)) * i32(U))
        ge = fx.max(i32(1), fx.min(g, T_))  # at most one workgroup per unit
        ksm = (T_ <= i32(cfg.CUS)).select(i32(1), i32(0))  # K split (make_phases): a call with no more units than CUs
        # Grid rule (auto != 0): seams are what a grid costs, so cut at tile boundaries when it pays.
        # With no more tiles than workgroups every tile is cut into k equal slices, k = the largest of 1, 2, 3, 4,
        # 8, 16, .. that the grid has room for (g // tiles): ge_a = tiles k workgroups, no workgroup crosses a tile
        # (slices of 2^j units are whole gate / up passes; 3 slices of 10 / 11 / 11 units measured ahead of 2 of 16
        # at 75 tiles, 5 and more unequal slices behind the next power of two).  The rule prices the workgroups
        # without work against the crossings (338 and 662 are fitted constants, a crossing costs SEAM tile-times):
        # aligned iff
        # tiles (CUS - ge_a) 338 < SEAM (662 CUS + 338 ge_a).
        tiles = T_ // i32(U)
        kf = g // fx.max(tiles, i32(1))
        kq = i32(1)
        for j in range_constexpr(1, U.bit_length()):
            kq = (kf >= i32(1 << j)).select(i32(1 << j), kq)
        if const_expr(U >= 3):
            kq = (kf == i32(3)).select(i32(3), kq)
        ge_a = tiles * kq
        pays = (tiles * (i32(cfg.CUS) - ge_a) * i32(338)) < (i32(cfg.SEAM) * (i32(662 * cfg.CUS) + i32(338) * ge_a))
        # ... and only for tiles of near-equal cost (always so with the direct plan; else the plan kernel says)
        two = i32(cut_tw(1)) + g - i32(1)
        rc = rcf if FITS else rsrc(cuts, (two + tiles) * i32(4))
        hdr = fx.Vector(bld(rc, (direct == i32(0)).select(i32(0), i32(OOB)), v4i(), AUXF))
        near = (direct != i32(0)) | ((uni(hdr[2]) & i32(2)) != i32(0))
        al = (auto != i32(0)) & (tiles > i32(0)) & (tiles <= g) & pays & near
        spu = i32(0)  # units per share of the pass-aligned cut (ZMoeConfig.pcut); 0: not used by this call
        gpal = i32(0)
        if const_expr(PCUT):
            pal = (auto != i32(0)) & (direct != i32(0)) & (tiles > i32(0)) & (tiles <= g) & (al.select(i32(1), i32(0)) == i32(0))
            if pal:  # the two divisions only in a call that takes the cut; every other call of the build skips them
                spu = fx.max(i32(PCUT) * ((T_ + i32(PCUT) * g - i32(1)) // (i32(PCUT) * g)), i32(PCUT))
                gpal = (T_ + spu - i32(1)) // spu
        ge = al.select(ge_a, ge)
        if const_expr(PCUT):
            ge = (spu != i32(0)).select(gpal, ge)
        # Otherwise (and not the direct plan): the work-based cut of the plan kernel (kernel/cut.py).  Rank w owns the
        # units [cut[w], cut[w + 1]): arithmetic from w and one table read.
        tab = (direct == i32(0)) & (al.select(i32(1), i32(0)) == i32(0))
        bad = (tab & (uni(hdr[1]) != g)).select(i32(1), i32(0))  # a table made for another grid (the host op never does that)
        ge = tab.select(fx.max(i32(1), fx.min(g, uni(hdr[0]))), ge)
        if const_expr(cfg.KBG):  # kbytes="gate": no phase of such a build reads ksm as the K split of `ksplit` (make_phases: KSP needs not KBP)
            ksm = kb_gate(T_, ge, cfg.KBN).select(i32(1), i32(0))
        if const_expr(cfg.NLG):  # nla="gate1": the deep one-unit ring iff every rank holds at most one unit (no K split in such a build)
            ksm = kb_gate(T_, ge, 1).select(i32(1), i32(0))
        live = (bid < ge) & (bad == i32(0))  # workers = the first ge launch ids (assumed to start first: module docstring), spread evenly over the XCDs
        w = live.select(xcd_rank(bid, ge, i32(cfg.XCDS), fx.min), bid)  # idle ids keep w >= ge
        if const_expr(BAL):  # equal-time shares: the plan's table is made for rank = launch id, rotated (header word 2: bit 4, r0 << 5)
            hb = uni(hdr[2])
            wb = bid + ge - ((hb >> i32(5)) & i32(7))
            wb = (wb >= ge).select(wb - ge, wb)
            w = (live & tab & ((hb & i32(16)) != i32(0))).select(wb, w)
        u0, u1 = unit_range(w, T_, ge)
        tk = w // kq  # aligned: slice jk of tile tk
        jk = w - tk * kq
        u0 = al.select(tk * i32(U) + jk * i32(U) // kq, u0)
        u1 = al.select(tk * i32(U) + (jk + i32(1)) * i32(U) // kq, u1)
        kq = al.select(kq, i32(0))  # 0: the equal-unit cut of the whole grid, or the plan's cut table
        if const_expr(PCUT):
            u0 = (spu != i32(0)).select(fx.min(w * spu, T_), u0)
            u1 = (spu != i32(0)).select(fx.min((w + i32(1)) * spu, T_), u1)
            # the share rides through the work phase in kq, as a negative number (the direct plan's tail reads
            # it back): no value more is live there than in the build without the cut, whose registers the sweeps then keep
            kq = (spu != i32(0)).select(i32(0) - spu, kq)
            spu = i32(0)
        cw = bld(rc, (tab & live).select((i32(CUT_HDR) + w) * i32(4), i32(OOB)), T.vec(2, T.i32), AUXF)
        u = live.select(tab.select(uni(fx.Vector(cw)[0]), u0), i32(0))
        u1 = live.select(tab.select(fx.min(uni(fx.Vector(cw)[1]), T_), u1), i32(0))
        kstamp(rkt, bid, tid, ktime.T_AUX1)  # schedule read
        if const_expr(len(STALL) == 3):  # debug build: this workgroup starts late
            ts0 = now()
            while ((w % i32(STALL[0])) == i32(STALL[1] % STALL[0])) & ((now() - ts0) < fx.Int64(STALL[2] * (TICKS_PER_S // 1_000_000))):
                rocdl.s_sleep(1)
        if const_expr(len(STALL) == 4):  # ... by blocks of STALL[3] ranks
            ts0 = now()
            while (((w // i32(STALL[3])) % i32(STALL[0])) == i32(STALL[1] % STALL[0])) & ((now() - ts0) < fx.Int64(STALL[2] * (TICKS_PER_S // 1_000_000))):
                rocdl.s_sleep(1)
        if const_expr(CHAIN):
            # Chain seams: the kinds of my two cuts (kernel/cut.py) say what I do with the tiles at my ends.  Order:
            #   stage 0  a chain cut on the right: my units of my last tile, gate / up only, h published, early flag;
            #   stage 1  everything between: whole tiles and K-seam pieces, each with its own down projection;
            #   stage 2  kind 1 on the left: I own the tile in front of / around my first unit: my units of it (possibly
            #            none), the wait for the early flags of the lower ranks that hold the others, the down projection.
            # What another workgroup waits for is published first, and the waiting work is the last a workgroup does.
            cok = tab & live
            mL = cok.select(uni(fx.Vector(cw)[0]).shrui(i32(ZC.CM_SH)), i32(0))
            mR = cok.select(uni(fx.Vector(cw)[1]).shrui(i32(ZC.CM_SH)), i32(0))
            u = live.select(tab.select(uni(fx.Vector(cw)[0]) & i32(CMASK), u0), i32(0))
            u1 = live.select(tab.select(fx.min(uni(fx.Vector(cw)[1]) & i32(CMASK), T_), u1), i32(0))
            tA = fx.max(u - i32(1), i32(0)) // i32(U)  # kind 1 on the left: the tile I own
            tB = fx.max(u1 - i32(1), i32(0)) // i32(U)  # a chain cut on the right: the tile I publish my units of
            rp = fx.max(u, tB * i32(U))
            h0 = ((mR != i32(0)) & (rp < u1)).select(i32(1), i32(0))
            ownl = mL == i32(1)
            if const_expr(COL):  # a column seam on my left (kind 3 + k): I run the last k column passes of the tile in front of me
                ownl = (mL == i32(1)) | (mL > i32(ZC.COL_K0))
            h2 = ownl.select(i32(1), i32(0))
            m1 = (mR != i32(0)).select(rp, u1)
            k, uc = chain_norm(i32(0), ownl.select((tA + i32(1)) * i32(U), u), m1, h0, h2)
            while k < i32(3):
                k0, k2 = k == i32(0), k == i32(2)
                st = k0.select(tB, k2.select(tA, uc // i32(U)))
                a = k0.select(rp, k2.select(u, uc)) - st * i32(U)
                b = k2.select(i32(U), k0.select(u1, fx.min(m1, (st + i32(1)) * i32(U))) - st * i32(U))
                if const_expr(COL):
                    cmv = k0.select((mR > i32(ZC.COL_K0)).select(i32(3), i32(1)), k2.select((mL > i32(ZC.COL_K0)).select(i32(4), i32(2)), i32(0)))
                    piece(L, tid, bid, rkt, hcap, st, a, b, w, M, ksm, x, w1, s1, w2, s2, sorted_ids, sorted_e, ws, hs, dbg, direct, topk_ids, rtb, cmv, g, flags, cuts, epoch, None, None, None, None, k0.select(mR, mL) - i32(ZC.COL_K0))
                else:
                    piece(L, tid, bid, rkt, hcap, st, a, b, w, M, ksm, x, w1, s1, w2, s2, sorted_ids, sorted_e, ws, hs, dbg, direct, topk_ids, rtb, k0.select(i32(1), k2.select(i32(2), i32(0))), g, flags, cuts, epoch)
                k, uc = chain_norm((k == i32(1)).select(k, k + i32(1)), (k == i32(1)).select(st * i32(U) + b, uc), m1, h0, h2)
        elif const_expr(FRONT):
            psl = i32(-1)  # slab index (tile + rank) of the piece before: its progress word says "complete" behind the next piece's gate / up
            while u < u1:
                st = u // i32(U)
                a = u - st * i32(U)
                b = fx.min(u1, (st + i32(1)) * i32(U)) - st * i32(U)
                piece(L, tid, bid, rkt, hcap, st, a, b, w, M, ksm, x, w1, s1, w2, s2, sorted_ids, sorted_e, ws, hs, dbg, direct, topk_ids, rtb, None, None, None, None, None, rcf, tlt, sbv, hbv, None, [flags, pcap, epoch, psl, direct])
                psl = st + w
                u = st * i32(U) + b
        else:
            while u < u1:
                st = u // i32(U)
                a = u - st * i32(U)
                b = fx.min(u1, (st + i32(1)) * i32(U)) - st * i32(U)
                piece(L, tid, bid, rkt, hcap, st, a, b, w, M, ksm, x, w1, s1, w2, s2, sorted_ids, sorted_e, ws, hs, dbg, direct, topk_ids, rtb, None, None, None, None, None, rcf, tlt, sbv, hbv)
                u = st * i32(U) + b

        # end of the workgroup: publish; the last R launch ids wait for the workers and reduce
        drain()
        kstamp(rkt, bid, tid, ktime.T_WORK_END)
        if const_expr(BALFB):  # ... and its busy time, a word on the line (pcap + 1 + launch id) of the flag buffer; 0: did not work
            rflags = rsrc(flags, (pcap + pcap + i32(1)) * i32(FLAG_STRIDE))
            tb1 = uni(fx.Int32(now() & fx.Int64(0xFFFFFFFF)))
            bst(live.select(fx.max(tb1 - tb0, i32(1)), i32(0)), rflags, (tid == i32(0)).select((pcap + i32(1) + bid) * i32(FLAG_STRIDE), i32(OOB)), AUXF)
        else:
            rflags = rsrc(flags, (g + i32(1)) * i32(FLAG_STRIDE))
        if const_expr(FRONT):  # the workgroup's last piece is complete (drain: every store has returned, all four wavefronts)
            fpub([flags, pcap, epoch, None, None, direct], tid, psl, i32(FULLG))
        publish(tid, w, ge, rflags, epoch)
        # reducers: one per CU, at most one per 64 B output line: the partials are summed by all co-resident
        # workgroups, not by a few
        R = fx.max(i32(1), fx.min(fx.min(g, i32(cfg.rcap)), M * i32(H // 32)))
        rho = bid - (g - R)
        csx = ([dbg, sorted_e],) if CS else ()  # ZMoeConfig.slab_cs: what the reducers read the channel factors with
        if rho >= i32(0):
            if const_expr(FRONT):  # the sorter plan's reducers follow the column frontier; the direct plans keep `tail`
                if const_expr(DIRECT):  # (decode: a share is a row or less and the reduction a few microseconds)
                    if direct != i32(0):
                        tail_d(L, tid, bid, rkt, rho, R, M, nv0, T_, kq, ge, bad, tab, spu, sorted_ids, sorted_w, rmeta, ws, y, direct, topk_w, topk_ids, rtb, cuts, rflags, epoch, *csx)
                    else:
                        tailf_s(L, tid, bid, rkt, rho, R, M, nv0, T_, kq, ge, bad, tab, spu, sorted_ids, sorted_w, rmeta, ws, y, direct, topk_w, topk_ids, rtb, cuts, rflags, epoch, flags, pcap, g)
                else:
                    tailf_s(L, tid, bid, rkt, rho, R, M, nv0, T_, kq, ge, bad, tab, spu, sorted_ids, sorted_w, rmeta, ws, y, direct, topk_w, topk_ids, rtb, cuts, rflags, epoch, flags, pcap, g)
            elif const_expr(DIRECT):
                if direct != i32(0):
                    tail_d(L, tid, bid, rkt, rho, R, M, nv0, T_, kq, ge, bad, tab, spu, sorted_ids, sorted_w, rmeta, ws, y, direct, topk_w, topk_ids, rtb, cuts, rflags, epoch, *csx)
                else:
                    tail_s(L, tid, bid, rkt, rho, R, M, nv0, T_, kq, ge, bad, tab, spu, sorted_ids, sorted_w, rmeta, ws, y, direct, topk_w, topk_ids, rtb, cuts, rflags, epoch, *csx)
            else:
                tail_s(L, tid, bid, rkt, rho, R, M, nv0, T_, kq, ge, bad, tab, spu, sorted_ids, sorted_w, rmeta, ws, y, direct, topk_w, topk_ids, rtb, cuts, rflags, epoch, *csx)
        if perr != i32(0):
            bst(i32(2), rflags, (tid == i32(0)).select(i32(0), i32(OOB)), AUXF)  # status: the direct plan does not apply
        kstamp(rkt, bid, tid, ktime.T_RED_END)

    kargs = list(inspect.signature(zmoe).parameters)
    if cfg.GAP:
        # ZMoeConfig.arg_gap: the same kernel behind an argument block with an unused 8 bytes after every
        # argument (g0 .. g23 are never read: nothing loads them, so no two argument loads are adjacent)
        zmoe_body = flyc.jit(zmoe)

        def zmoe_gap(
            x: fx.Int64, g0: fx.Int64, w1: fx.Int64, g1: fx.Int64, s1: fx.Int64, g2: fx.Int64, w2: fx.Int64, g3: fx.Int64,
            s2: fx.Int64, g4: fx.Int64, sorted_ids: fx.Int64, g5: fx.Int64, sorted_w: fx.Int64, g6: fx.Int64,
            sorted_e: fx.Int64, g7: fx.Int64, num_valid: fx.Int64, g8: fx.Int64, rmeta: fx.Int64, g9: fx.Int64,
            ws: fx.Int64, g10: fx.Int64, hs: fx.Int64, g11: fx.Int64, flags: fx.Int64, g12: fx.Int64, y: fx.Int64, g13: fx.Int64,
            dbg: fx.Int64, g14: fx.Int64, M: fx.Int32, g15: fx.Int64, epoch: fx.Int32, g16: fx.Int64, hcap: fx.Int32, g17: fx.Int64,
            topk_ids: fx.Int64, g18: fx.Int64, topk_w: fx.Int64, g19: fx.Int64, direct: fx.Int32, g20: fx.Int64,
            auto: fx.Int32, g21: fx.Int64, ps: fx.Int64, g22: fx.Int64, pcap: fx.Int32, g23: fx.Int64,
        ):  # fmt: skip
            zmoe_body(x, w1, s1, w2, s2, sorted_ids, sorted_w, sorted_e, num_valid, rmeta, ws, hs, flags, y, dbg, M, epoch, hcap, topk_ids, topk_w, direct, auto, ps, pcap)

        gargs = list(inspect.signature(zmoe_gap).parameters)
        assert [a for a in gargs if a in kargs] == kargs and len(gargs) == 2 * len(kargs)
        kernel = flyc.kernel(name="zmoe", known_block_size=[256, 1, 1])(zmoe_gap)
    else:
        gargs = kargs
        kernel = flyc.kernel(name="zmoe", known_block_size=[256, 1, 1])(zmoe)

    def launch(
        x: fx.Int64,
        w1: fx.Int64,
        s1: fx.Int64,
        w2: fx.Int64,
        s2: fx.Int64,
        sorted_ids: fx.Int64,
        sorted_w: fx.Int64,
        sorted_e: fx.Int64,
        num_valid: fx.Int64,
        rmeta: fx.Int64,
        ws: fx.Int64,
        hs: fx.Int64,
        flags: fx.Int64,
        y: fx.Int64,
        dbg: fx.Int64,
        M: fx.Int32,
        epoch: fx.Int32,
        hcap: fx.Int32,
        topk_ids: fx.Int64,
        topk_w: fx.Int64,
        direct: fx.Int32,
        auto: fx.Int32,
        ps: fx.Int64,
        pcap: fx.Int32,
        grid: fx.Int32,
        stream: fx.Stream,
    ):
        loc = locals()
        if const_expr(len(gargs) == len(kargs)):
            kernel(*[loc[k] for k in kargs]).launch(grid=(fx.Int64(grid), 1, 1), block=(256, 1, 1), stream=stream)
        else:
            kernel(*[loc[k] if k in loc else fx.Int64(0) for k in gargs]).launch(grid=(fx.Int64(grid), 1, 1), block=(256, 1, 1), stream=stream)

    assert list(inspect.signature(launch).parameters) == kargs + ["grid", "stream"]
    return flyc.jit(launch)


def compile_plan_tail(cfg: ZMoeConfig, model=None, one=False, p1kt=False, p1skew=(), p1dead=None, p1uni=True):
    """One tiny kernel after the sorter:
    rmeta[token * K + slot] = sorted position of that route.  Never cleared: the reducer validates by reading
    sorted_ids back.
    With an expert mask (nmap > 0) the sorter emits LOCAL expert indices (rank among the enabled experts);
    sorted_e[tile] is rewritten to the global id through emap, so the weights stay indexed by global id.
    Workgroup 0 also writes the work-based cut for a grid of g into `cuts` (kernel/cut.py: cost of every tile from its
    real 16-row blocks, prefix sum over the tiles, then per tile the ranks whose ideal cut w C / ge lies inside it,
    snapped to the tile's boundaries when nearer than the seam is worth; and the ranks that write the tile).
    Arithmetic only: two prefix sums and a scatter, no search.  A 16-row block is real iff its first row is (the
    sorter pads an expert at the end of its last tile).
    model: the cut's cost model (kernel/cut.py CostModel; None: the default one, ZC.model).
    one (ZMoeConfig.plan_one): instead, the kernel that is the sorter AND this tail (zmoe_plan1 below): the
    cut-table code is the same, a tile's real 16-row blocks are read from a table in LDS instead of from sorted_ids.
    p1kt (debug build of it): thread 0 of every workgroup stores the clock (10 ns ticks, low word) at its stages into
    `dbg` (8 dwords per workgroup: start, scan, published, counts seen, prefix, table (the table workgroup), scatter, end).
    p1skew = (mask, us) (debug build of it, as ZMoeConfig.wskew): the wavefronts v with bit v of `mask` set sleep `us`
    microseconds behind every barrier of the one-launch plan's own code and behind its scan: a missing barrier around an
    LDS value another wavefront reads then gives wrong buffers on an idle GPU, which a skew test sees ((mask, us, 2):
    calibration, the barrier in front of the group cells' reads is left out: the test must then report wrong plans;
    a build without that barrier is for a GPU of your own, never one that others share).
    p1dead (tests): the deadline of its flag wait in seconds instead of cfg.deadline_s (0: every wait gives up at once).
    p1uni (tests; False: the earlier wait, where each wavefront decided the deadline by its own clock)."""
    K, BM, nm, U = cfg.K, cfg.BM, cfg.nm, cfg.U
    model = model or ZC.model(cfg.H, cfg.bpe, nm)
    ONE = bool(one)
    assert not ONE or (cfg.DUP and cfg.E <= min(cfg.CUS, 256) and cfg.share_n == 1), "plan_one: dup_check, E <= 256 (a lane and a workgroup per expert), share_n = 1"

    def blocks_of(src, t, nt, M):
        """Real 16-row blocks of sorter tile t (0: no such tile).  src: the resource over sorted_ids (a 16-row block is
        real iff its first row is); one: the LDS base, the tile table of zmoe_plan1."""
        if ONE:
            return (t < nt).select(i32(lds_ld(src, i32(P1_TN) + (t < nt).select(t, i32(0)) * i32(4))), i32(0))
        n = i32(1)
        for mi in range(1, nm):
            head = i32(bld(src, (t * i32(BM) + i32(mi * 16)) * i32(4), T.i32)) & i32(0xFFFFFF)
            n = n + (head < M).select(i32(1), i32(0))
        return (t < nt).select(n, i32(0))

    def ids_src(L, sorted_ids, nv0):  # what blocks_of reads
        return L if ONE else rsrc(sorted_ids, nv0 * i32(4))
    CB = [ZC.cost_blocks(n, U, model) for n in range(1, nm + 1)]
    SK = [ZC.snap_k(n, U, model) for n in range(1, nm + 1)]
    CHN = cfg.chain_on  # chain seams: the plan decides per call (kernel/cut.py: chain_ok) and names every tile's owner
    DB = [ZC.lump_blocks(n, U, model) for n in range(1, nm + 1)]
    CHK = int(model.chain_k)
    NCPT = [cfg.ncp(n) for n in range(1, nm + 1)]
    COLP = cfg.bal_col
    assert not CHN or CB[0] >= 2
    FLAT, SNAP_S = int(model.flat), int(model.snap_s)
    sel = lambda c, a, b: c.select(a, b)  # noqa: E731

    def cost_of(rsid, t, nt, M):  # tile t -> (cost blocks, snap constant) from its real 16-row blocks; no such tile: 0
        n = blocks_of(rsid, t, nt, M)
        c, sk = i32(0), i32(0)
        for j in range(nm):
            c = (n == i32(j + 1)).select(i32(CB[j]), c)
            sk = (n == i32(j + 1)).select(i32(SK[j]), sk)
        if CHN:  # the tile's lump
            dl = i32(1)
            for j in range(nm):
                dl = (n == i32(j + 1)).select(i32(DB[j]), dl)
            if cfg.bal_on:  # ... and the column passes of its down projection
                ncp = i32(NCPT[0])
                for j in range(nm):
                    ncp = (n == i32(j + 1)).select(i32(NCPT[j]), ncp)
                return c, sk, dl, ncp
            return c, sk, dl
        return c, sk

    @flyc.jit
    def cut_table(L, tid, nv0, M, g, sorted_ids, cuts):
        nt = nv0 // i32(BM)
        rsid = ids_src(L, sorted_ids, nv0)
        two = i32(cut_tw(1)) + g - i32(1)
        rc = rsrc(cuts, (two + nt) * i32(4))
        CH = (nt + i32(255)) // i32(256)  # thread tid owns the tiles [tid * CH, +CH)
        t0 = tid * CH
        # cost of my tiles and the costliest of them
        k = i32(0)
        mine, cmx = i32(0), i32(0)
        while k < CH:
            c = cost_of(rsid, t0 + k, nt, M)[0]
            mine = mine + c
            cmx = fx.max(cmx, c)
            k = k + i32(1)
        if const_expr(ONE):  # the same three numbers by sums over groups of lanes (two LDS round trips instead of 64)
            before, C, cmax = p1_sum(L, tid, mine, cmx, True)
        else:
            lds_st(L, tid * i32(4), mine)
            lds_st(L, i32(1024) + tid * i32(4), cmx)
            wait_lgkm0()
            gpu.barrier()
            # prefix over the 256 threads: cost in front of my tiles, in total, the costliest tile
            before, C, cmax = i32(0), i32(0), i32(0)
            j = i32(0)
            while j < i32(256):
                vs = fx.Vector(lds_ld(L, j * i32(4), v4i(), 16))
                vm = fx.Vector(lds_ld(L, i32(1024) + j * i32(4), v4i(), 16))
                for q in range_constexpr(4):
                    before = before + ((j + i32(q)) < tid).select(i32(vs[q]), i32(0))
                    C = C + i32(vs[q])
                    cmax = fx.max(cmax, i32(vm[q]))
                j = j + i32(4)
            C, cmax = uni(C), uni(cmax)
        same = nt * cmax == C  # tiles of one cost: the equal-unit cut, nothing snapped
        near = ZC.near_equal(nt, C, cmax, FLAT, i32).select(i32(2), i32(0))
        flat = ZC.flat_rule(nt, i32(U), g, C, cmax, FLAT, fx.max, fx.min, i32)
        C = flat.select(nt, C)
        cmax = flat.select(i32(1), cmax)
        ge = ZC.workers(g, C, cmax, i32(U), fx.max, fx.min, i32)
        Cd = fx.max(C, i32(1))
        z = tid == i32(0)
        bst(fx.Vector.from_elements([ge, g, flat.select(i32(1), i32(0)) | near, C], fx.Int32), rc, z.select(i32(0), i32(OOB)), AUXF)
        bst(nt * i32(U), rc, z.select((i32(CUT_HDR) + ge) * i32(4), i32(OOB)), AUXF)
        bst(i32(0), rc, (z & (nt == i32(0))).select(i32(CUT_HDR * 4), i32(OOB)), AUXF)
        NW = (cmax * ge) // Cd + i32(1)  # ideal cuts inside one tile, at most
        P = flat.select(t0, before)
        k = i32(0)
        while k < CH:
            t = t0 + k
            ok = t < nt
            cs = cost_of(rsid, t, nt, M)
            c, sk = cs[0], cs[1]
            c = flat.select(ok.select(i32(1), i32(0)), c)
            th = same.select(i32(0), ZC.snap_dist(C, ge, sk, SNAP_S, fx.min, i32))
            lo, hi = ZC.cdiv(P * ge, Cd, i32), ZC.cdiv((P + c) * ge, Cd, i32)
            a_lo, a_hi = i32(-1), i32(-1)
            own = lo - i32(1)  # chain seams: the rank that holds the tile's lump (no cut does: the rank in front of the first)
            if const_expr(CHN):  # chain seams: the kind of this tile's cuts (not with the count line: whole tiles)
                dl, c2 = cs[2], fx.max(c, i32(2))
                kind = ZC.chain_kind(hi - lo, lo * C - P * ge, c2, dl, ge, C, CHK, fx.min, i32) & (t < nt) & (flat.select(i32(1), i32(0)) == i32(0))
            i = i32(0)
            while i < NW:
                w = lo + i
                inw = ok & (w < hi)
                a = ZC.cut_in_tile(w * C - P * ge, fx.max(c, i32(1)), ge, i32(U), th, sel, i32)
                cword = t * i32(U) + a
                if const_expr(CHN):
                    ac, km, o = ZC.chain_cut(w * C - P * ge, c2, dl, ge, i32(U), C, ((w + i32(1)) >= hi).select(i32(1), i32(0)), sel, fx.min, i32)
                    cword = kind.select((t * i32(U) + ac) | (km << i32(ZC.CM_SH)), cword)
                    own = (inw & (o != i32(0))).select(w, own)
                bst(cword, rc, inw.select((i32(CUT_HDR) + w) * i32(4), i32(OOB)), AUXF)
                a_lo = (inw & (i == i32(0))).select(a, a_lo)
                a_hi = inw.select(a, a_hi)
                i = i + i32(1)
            wf = (a_lo == i32(0)).select(lo, lo - i32(1))
            wl = (a_hi == i32(U)).select(hi - i32(2), hi - i32(1))
            word = wf | ((wl - wf + i32(1)) << i32(TW_SH))
            if const_expr(CHN):  # a chain tile: one slab, its owner's
                word = kind.select(own | i32(1 << TW_SH), word)
            bst(word, rc, ok.select((two + t) * i32(4), i32(OOB)), AUXF)
            P = P + c
            k = k + i32(1)

    LOCK = cfg.LOCK

    @flyc.jit
    def cut_table_lock(L, tid, nv0, M, g, sorted_ids, cuts, kh):
        """cfg.lock_on: cut_table() for a line whose first kh tiles are the row pieces of the hot
        experts, one rank each (ranks 0 .. kh - 1: cut[w] = w U, the tile's writers (w, 1)); the tiles behind them are
        the cold line, cut by work over the ranks kh .. g - 1 (the rule keeps kh < g).  kh = 0: cut_table(), word for
        word.  Header word 2 of a locked plan: bit 0 = the cold line's count line, bit 2 set, bit 1 (near-equal tiles:
        what lets the compute kernel take the aligned grid) clear; word 3 = C of the cold line."""
        nt = nv0 // i32(BM)
        rsid = ids_src(L, sorted_ids, nv0)
        two = i32(cut_tw(1)) + g - i32(1)
        rc = rsrc(cuts, (two + nt) * i32(4))
        CH = (nt + i32(255)) // i32(256)  # thread tid owns the tiles [tid * CH, +CH)
        t0 = tid * CH
        gc, ntc = g - kh, nt - kh  # ranks and tiles of the cold line
        k = i32(0)
        mine, cmx = i32(0), i32(0)
        while k < CH:
            c = ((t0 + k) >= kh).select(cost_of(rsid, t0 + k, nt, M)[0], i32(0))
            mine = mine + c
            cmx = fx.max(cmx, c)
            k = k + i32(1)
        if const_expr(ONE):  # (the one-launch plan: the three numbers by sums over groups of lanes, as cut_table)
            before, C, cmax = p1_sum(L, tid, mine, cmx, True)
        else:
            lds_st(L, tid * i32(4), mine)
            lds_st(L, i32(1024) + tid * i32(4), cmx)
            wait_lgkm0()
            gpu.barrier()
            if const_expr(bool(cfg.wskew) and "L" in cfg.wskew[2]):  # debug build: wavefront skew behind the barrier
                ts0 = now()
                while (((i32(cfg.wskew[0]) >> uni(tid // i32(64))) & i32(1)) != i32(0)) & ((now() - ts0) < fx.Int64(cfg.wskew[1] * (TICKS_PER_S // 1_000_000))):
                    rocdl.s_sleep(1)
            before, C, cmax = i32(0), i32(0), i32(0)
            j = i32(0)
            while j < i32(256):
                vs = fx.Vector(lds_ld(L, j * i32(4), v4i(), 16))
                vm = fx.Vector(lds_ld(L, i32(1024) + j * i32(4), v4i(), 16))
                for q in range_constexpr(4):
                    before = before + ((j + i32(q)) < tid).select(i32(vs[q]), i32(0))
                    C = C + i32(vs[q])
                    cmax = fx.max(cmax, i32(vm[q]))
                j = j + i32(4)
            C, cmax = uni(C), uni(cmax)
        same = ntc * cmax == C
        near = ZC.near_equal(ntc, C, cmax, FLAT, i32).select(i32(2), i32(0))
        flat = ZC.flat_rule(ntc, i32(U), gc, C, cmax, FLAT, fx.max, fx.min, i32)
        C = flat.select(ntc, C)
        cmax = flat.select(i32(1), cmax)
        gec = ZC.workers(gc, C, cmax, i32(U), fx.max, fx.min, i32)
        ge = kh + gec
        Cd = fx.max(C, i32(1))
        z = tid == i32(0)
        fl = flat.select(i32(1), i32(0))
        bst(fx.Vector.from_elements([ge, g, (kh > i32(0)).select(fl | i32(4), fl | near), C], fx.Int32), rc, z.select(i32(0), i32(OOB)), AUXF)
        bst(nt * i32(U), rc, z.select((i32(CUT_HDR) + ge) * i32(4), i32(OOB)), AUXF)
        bst(i32(0), rc, (z & (nt == i32(0))).select(i32(CUT_HDR * 4), i32(OOB)), AUXF)
        NW = (cmax * gec) // Cd + i32(1)  # ideal cuts inside one tile, at most
        P = flat.select(fx.max(t0 - kh, i32(0)), before)
        k = i32(0)
        while k < CH:
            t = t0 + k
            ok = t < nt
            hot = t < kh
            cs = cost_of(rsid, t, nt, M)
            c, sk = hot.select(i32(0), cs[0]), cs[1]
            c = flat.select((ok & (t >= kh)).select(i32(1), i32(0)), c)
            th = same.select(i32(0), ZC.snap_dist(C, gec, sk, SNAP_S, fx.min, i32))
            lo, hi = ZC.cdiv(P * gec, Cd, i32), ZC.cdiv((P + c) * gec, Cd, i32)
            a_lo, a_hi = i32(-1), i32(-1)
            i = i32(0)
            while i < NW:
                w = lo + i
                inw = ok & (w < hi)  # (a hot tile has no cost on the cold line: lo = hi)
                a = ZC.cut_in_tile(w * C - P * gec, fx.max(c, i32(1)), gec, i32(U), th, sel, i32)
                bst(t * i32(U) + a, rc, inw.select((i32(CUT_HDR) + kh + w) * i32(4), i32(OOB)), AUXF)
                a_lo = (inw & (i == i32(0))).select(a, a_lo)
                a_hi = inw.select(a, a_hi)
                i = i + i32(1)
            wf = (a_lo == i32(0)).select(lo, lo - i32(1))
            wl = (a_hi == i32(U)).select(hi - i32(2), hi - i32(1))
            word = hot.select(t | i32(1 << TW_SH), (kh + wf) | ((wl - wf + i32(1)) << i32(TW_SH)))
            bst(word, rc, ok.select((two + t) * i32(4), i32(OOB)), AUXF)
            bst(t * i32(U), rc, (ok & hot).select((i32(CUT_HDR) + t) * i32(4), i32(OOB)), AUXF)  # a hot rank: its one tile
            P = P + c
            k = k + i32(1)

    # ---- equal-TIME shares (ZMoeConfig.bal_on; kernel/cut.py bal_*): the cut table with the ideal cut of
    #      rank w weighted by the factor of its XCD, x_w = C A(w) / A(ge); always the cut by work (no count line),
    #      chain seams by the rule above.  bal_fb: first the factors are moved by the busy words of the previous launch.
    BAL, BALFB = cfg.bal_on, cfg.bal_on and cfg.bal_fb

    @flyc.jit
    def cut_table_bal(L, tid, nv0, M, g, sorted_ids, cuts, bal, flags, cap):
        nt = nv0 // i32(BM)
        rsid = rsrc(sorted_ids, nv0 * i32(4))
        two = i32(cut_tw(1)) + g - i32(1)
        rc = rsrc(cuts, (two + nt) * i32(4))
        rb = rsrc(bal, i32(ZC.BAL_WORDS * 4))
        CH = (nt + i32(255)) // i32(256)
        t0 = tid * CH
        k = i32(0)
        mine, cmx = i32(0), i32(0)
        while k < CH:
            c = cost_of(rsid, t0 + k, nt, M)[0]
            mine = mine + c
            cmx = fx.max(cmx, c)
            k = k + i32(1)
        lds_st(L, tid * i32(4), mine)
        lds_st(L, i32(1024) + tid * i32(4), cmx)
        if const_expr(BALFB):
            # the busy words of the previous launch: thread tid reads those of the launch ids tid, tid + 256, .. (all
            # on XCD tid % 8) and clears them (a plan with no launch behind it must not be counted twice)
            rfl = rsrc(flags, (cap + cap + i32(1)) * i32(FLAG_STRIDE))
            sb, nb = i32(0), i32(0)
            j = tid
            while j < g:
                bo = (cap + i32(1) + j) * i32(FLAG_STRIDE)
                bw = i32(bld(rfl, bo, T.i32, AUXF))
                sb = sb + (bw >> i32(4))  # 160 ns units: the sum of an XCD stays far below 2^31
                nb = nb + (bw != i32(0)).select(i32(1), i32(0))
                bst(i32(0), rfl, bo, AUXF)
                j = j + i32(256)
            lds_st(L, i32(2048) + tid * i32(4), sb)
            lds_st(L, i32(3072) + tid * i32(4), nb)
        wait_lgkm0()
        gpu.barrier()
        before, C, cmax = i32(0), i32(0), i32(0)
        SBX, NBX = [i32(0)] * 8, [i32(0)] * 8
        j = i32(0)
        while j < i32(256):
            vs = fx.Vector(lds_ld(L, j * i32(4), v4i(), 16))
            vm = fx.Vector(lds_ld(L, i32(1024) + j * i32(4), v4i(), 16))
            for q in range_constexpr(4):
                before = before + ((j + i32(q)) < tid).select(i32(vs[q]), i32(0))
                C = C + i32(vs[q])
                cmax = fx.max(cmax, i32(vm[q]))
            if const_expr(BALFB):
                vb = fx.Vector(lds_ld(L, i32(2048) + j * i32(4), v4i(), 16))
                vn = fx.Vector(lds_ld(L, i32(3072) + j * i32(4), v4i(), 16))
                up = (j & i32(4)) != i32(0)
                for q in range_constexpr(4):
                    SBX[q] = SBX[q] + up.select(i32(0), i32(vb[q]))
                    SBX[q + 4] = SBX[q + 4] + up.select(i32(vb[q]), i32(0))
                    NBX[q] = NBX[q] + up.select(i32(0), i32(vn[q]))
                    NBX[q + 4] = NBX[q + 4] + up.select(i32(vn[q]), i32(0))
            j = j + i32(4)
        C, cmax = uni(C), uni(cmax)
        z = tid == i32(0)
        st0 = fx.Vector(bld(rb, i32(0), v4i(), AUXF))
        st1 = fx.Vector(bld(rb, i32(16), v4i(), AUXF))
        st2 = fx.Vector(bld(rb, i32(32), v4i(), AUXF))
        st3 = fx.Vector(bld(rb, i32(48), v4i(), AUXF))
        phi = [uni(st0[q]) for q in range(4)] + [uni(st1[q]) for q in range(4)]
        if const_expr(BALFB):
            # previous-launch feedback: mean busy time of every XCD -> its factor is multiplied by (mean of the 8 / its
            # own) ^ gain when it is further than the dead band from 1.  fp32: the factors are data, not the cut.
            gain, dead, upd, glast = uni(st2[0]), uni(st2[1]), uni(st2[2]), uni(st3[0])
            SBX, NBX = [uni(v) for v in SBX], [uni(v) for v in NBX]
            valid = glast == g
            ms, msum = [], fx.Float32(0.0)
            for q in range_constexpr(8):
                valid = valid & (NBX[q] > i32(0))
                mq = SBX[q].to(fx.Float32) / fx.max(NBX[q], i32(1)).to(fx.Float32)
                ms.append(mq)
                msum = msum + mq
            mbar = msum * fx.Float32(0.125)
            gf = gain.to(fx.Float32) * fx.Float32(1.0 / 256.0)
            dmax, nphi, moved, fsum = i32(0), [], i32(0), fx.Float32(0.0)
            for q in range_constexpr(8):
                rho = mbar / fx.max(ms[q], fx.Float32(1.0)) - fx.Float32(1.0)
                ad = (rho < fx.Float32(0.0)).select(fx.Float32(0.0) - rho, rho)
                adi = fx.Float32(fx.min(ad, fx.Float32(1.0)) * fx.Float32(65536.0)).to(fx.Int32)
                mv = valid & (adi > dead)
                pf = phi[q].to(fx.Float32)
                pf = mv.select(pf * (fx.Float32(1.0) + rho * gf), pf)
                nphi.append(pf)
                fsum = fsum + pf
                moved = moved | mv.select(i32(1), i32(0))
                dmax = fx.max(dmax, valid.select(adi, i32(0)))
            # the factors keep the mean 1.0 (only their ratios enter the cut; without this the mean drifts to the clamp)
            fsc = fx.Float32(8.0 * ZC.BAL_SC) / fx.max(fsum, fx.Float32(1.0))
            phi = [uni((moved != i32(0)).select(fx.Float32(fx.roundeven(nphi[q] * fsc)).to(fx.Int32), phi[q])) for q in range(8)]
            bst(fx.Vector.from_elements(phi[:4], fx.Int32), rb, z.select(i32(0), i32(OOB)), AUXF)
            bst(fx.Vector.from_elements(phi[4:], fx.Int32), rb, z.select(i32(16), i32(OOB)), AUXF)
            bst(upd + uni(moved), rb, z.select(i32(4 * ZC.BAL_UPD), i32(OOB)), AUXF)
            bst(uni(dmax), rb, z.select(i32(4 * ZC.BAL_DEV), i32(OOB)), AUXF)
            bst(g, rb, z.select(i32(4 * ZC.BAL_G), i32(OOB)), AUXF)
        phi = [fx.min(i32(ZC.BAL_HI), fx.max(i32(ZC.BAL_LO), v)) for v in phi]
        same = nt * cmax == C
        ge = ZC.workers(g, C, cmax, i32(U), fx.max, fx.min, i32)
        Cd = fx.max(C, i32(1))
        wok = ZC.bal_ok(C, cmax, ge, i32(U), i32)
        r0 = ZC.bal_r0(phi, wok & ((ge % i32(8)) == i32(0)) & (g <= i32(cfg.CUS)), sel, i32, COLP)
        Xc, Xl = ZC.bal_x(ZC.bal_rotate(phi, r0, sel, i32), C, ge, wok, sel, fx.min, fx.max, i32, COLP)
        Xc, Xl = [uni(v) for v in Xc], [uni(v) for v in Xl]
        bst(fx.Vector.from_elements([ge, g, i32(16) | (r0 << i32(5)), C], fx.Int32), rc, z.select(i32(0), i32(OOB)), AUXF)
        bst(nt * i32(U), rc, z.select((i32(CUT_HDR) + ge) * i32(4), i32(OOB)), AUXF)
        bst(i32(0), rc, (z if COLP else (z & (nt == i32(0)))).select(i32(CUT_HDR * 4), i32(OOB)), AUXF)
        EB = i32(1 if COLP else 0)  # bal_col: a cut on a tile boundary belongs to the tile in front of it (kernel/cut.py bal_table)
        NW = (cmax * ge * i32(5)) // (Cd * i32(4)) + i32(2)  # ideal cuts inside one tile, at most (a share is at least 0.8 C / ge)
        P = before
        k = i32(0)
        while k < CH:
            t = t0 + k
            ok = t < nt
            cs = cost_of(rsid, t, nt, M)
            c, sk, dl = cs[0], cs[1], cs[2]
            th = same.select(i32(0), ZC.snap_dist(C, ge, sk, SNAP_S, fx.min, i32))
            lo = ZC.bal_inv(P * ge + EB, Xc, Xl, C, ge, sel, fx.min, fx.max, i32)
            hi = ZC.bal_inv((P + c) * ge + EB, Xc, Xl, C, ge, sel, fx.min, fx.max, i32)
            a_lo, a_hi = i32(-1), i32(-1)
            own = lo - i32(1)
            c2 = fx.max(c, i32(2))
            kind = ZC.chain_kind(hi - lo, ZC.bal_pos(lo, Xc, Xl, C, ge, sel, i32) - P * ge, c2, dl, ge, C, CHK, fx.min, i32) & (t < nt)
            i = i32(0)
            xw = ZC.bal_pos(lo, Xc, Xl, C, ge, sel, i32)
            while i < NW:
                w = lo + i
                inw = ok & (w < hi)
                xn = ZC.bal_pos(w + i32(1), Xc, Xl, C, ge, sel, i32)
                D = xw - P * ge
                a = ZC.cut_in_tile(D, fx.max(c, i32(1)), ge, i32(U), th, sel, i32)
                ac, km, o = ZC.chain_cut(D, c2, dl, ge, i32(U), xn - xw, ((w + i32(1)) >= hi).select(i32(1), i32(0)), sel, fx.min, i32)
                if const_expr(COLP):
                    km, o = ZC.col_cut(D, c2, dl, ge, cs[3], km, o, (hi - lo) == i32(1), sel, fx.min, i32)
                cword = kind.select((t * i32(U) + ac) | (km << i32(ZC.CM_SH)), t * i32(U) + a)
                own = (inw & (o != i32(0))).select(w, own)
                bst(cword, rc, inw.select((i32(CUT_HDR) + w) * i32(4), i32(OOB)), AUXF)
                a_lo = (inw & (i == i32(0))).select(a, a_lo)
                a_hi = inw.select(a, a_hi)
                xw = xn
                i = i + i32(1)
            wf = (a_lo == i32(0)).select(lo, lo - i32(1))
            wl = (a_hi == i32(U)).select(hi - i32(2), hi - i32(1))
            word = kind.select(own | i32(1 << TW_SH), wf | ((wl - wf + i32(1)) << i32(TW_SH)))
            bst(word, rc, ok.select((two + t) * i32(4), i32(OOB)), AUXF)
            P = P + c
            k = k + i32(1)

    LVT = cfg.LVT
    low = fit_low_model(cfg, model)
    CBL = [ZC.cost_blocks(n, U, low) for n in range(1, nm + 1)]
    SKL = [ZC.snap_k(n, U, low) for n in range(1, nm + 1)]
    # LDS of the plan tail: 4 KiB (a 16 B cell per lane); cfg.fit: + 16 group cells of 32 B and a 32 B dump cell per lane
    PS_G, PS_D = 4096, 4096 + 512
    PLS = fx.struct(type("PlanShared", (), {"__annotations__": {"buf": fx.Array[fx.Int8, 4096 + (512 + 256 * 32 if cfg.fit else 0), 16]}}))
    assert LVT <= 4, "the fit plan tail counts the sub-tiles of four levels below the build's height"

    def n16_of(rsid, t, nt, M):  # real 16-row blocks of sorter tile t (0: no such tile)
        return blocks_of(rsid, t, nt, M)

    def cost_nb(nb, top):  # (cost blocks, snap constant) of a tile with nb real 16-row blocks (0: none); top: the build's own height
        c, sk = i32(0), i32(0)
        for j in range(nm):
            c = (nb == i32(j + 1)).select(top.select(i32(CB[j]), i32(CBL[j])), c)
            sk = (nb == i32(j + 1)).select(top.select(i32(SK[j]), i32(SKL[j])), sk)
        return c, sk

    def psum4(L, tid, v):
        """v: four values (>= 0) per lane -> per value (sum over the lanes in front of mine, sum over all 256 lanes, max
        over all lanes): groups of 16 lanes, then the 16 group totals; two LDS round trips (32 loads per lane; the
        serial scan of cut_table is 128).  32-bit sums: no limit on the number of tiles."""
        g16, r = tid // i32(16), tid % i32(16)
        lds_st(L, tid * i32(16), fx.Vector.from_elements(v, fx.Int32), 16)
        wait_lgkm0()
        gpu.barrier()
        grp = [fx.Vector(lds_ld(L + g16 * i32(256), c * 16, v4i(), 16)) for c in range(16)]
        pre, tot, mx = [i32(0)] * 4, [i32(0)] * 4, [i32(0)] * 4
        for c in range(16):
            for q in range(4):
                x = i32(grp[c][q])
                tot[q] = tot[q] + x
                mx[q] = fx.max(mx[q], x)
                pre[q] = pre[q] + (i32(c) < r).select(x, i32(0))
        cell = (r == i32(0)).select(L + i32(PS_G) + g16 * i32(32), L + i32(PS_D) + tid * i32(32))
        lds_st(cell, 0, fx.Vector.from_elements(tot, fx.Int32), 16)
        lds_st(cell, 16, fx.Vector.from_elements(mx, fx.Int32), 16)
        wait_lgkm0()
        gpu.barrier()
        gt = [(fx.Vector(lds_ld(L, PS_G + c * 32, v4i(), 16)), fx.Vector(lds_ld(L, PS_G + c * 32 + 16, v4i(), 16))) for c in range(16)]
        all_, amx = [i32(0)] * 4, [i32(0)] * 4
        for c in range(16):
            for q in range(4):
                x = i32(gt[c][0][q])
                all_[q] = all_[q] + x
                amx[q] = fx.max(amx[q], i32(gt[c][1][q]))
                pre[q] = pre[q] + (i32(c) < g16).select(x, i32(0))
        wait_lgkm0()  # my reads are done before the scratch is written again
        gpu.barrier()
        return pre, [uni(x) for x in all_], [uni(x) for x in amx]

    @flyc.jit
    def cut_table_fit(L, tid, nv0, M, g, sorted_ids, cuts):
        """cfg.fit: the sorter's BM-row tiles split into sub-tiles of 16 << lv rows, lv = the smallest
        level whose sub-tile count fits the grid g (else the tiles as they are); the cut table of cut_table() over
        those sub-tiles, and two tables: slot (sorter tile, sub-tile) -> (tile, first writer | writers << TW_SH) for
        the reducers, tile -> first 16-row block | real blocks << 24 for the workers.  Any number of tiles."""
        nt = nv0 // i32(BM)
        rsid = ids_src(L, sorted_ids, nv0)
        two = i32(cut_tw(1)) + g - i32(1)
        rc = rsrc(cuts, (two + g + nt * i32(2 * nm + 1)) * i32(4))
        CH = (nt + i32(255)) // i32(256)  # thread tid owns the sorter tiles [tid * CH, +CH)
        t0 = tid * CH
        # sub-tiles of my tiles at the levels below the build's height (at that height: the tiles themselves)
        k = i32(0)
        c0, c1, c2, c3 = i32(0), i32(0), i32(0), i32(0)
        while k < CH:
            n = n16_of(rsid, t0 + k, nt, M)
            c0 = c0 + n
            c1 = c1 + ((n + i32(1)) >> i32(1))
            c2 = c2 + ((n + i32(3)) >> i32(2))
            c3 = c3 + ((n + i32(7)) >> i32(3))
            k = k + i32(1)
        bef, tot, _ = psum4(L, tid, [c0, c1, c2, c3])
        lv, ntl, cb = i32(LVT), nt, fx.min(t0, nt)
        for l_ in range_constexpr(LVT - 1, -1, -1):  # the counts fall with the level: the last hit is the smallest level that fits
            hit = tot[l_] <= g
            lv, ntl, cb = hit.select(i32(l_), lv), hit.select(tot[l_], ntl), hit.select(bef[l_], cb)
        lv, ntl = uni(lv), uni(ntl)
        S, hb = i32(nm) >> lv, i32(1) << lv  # sub-tiles per sorter tile, 16-row blocks per sub-tile
        top = lv == i32(LVT)
        # cost of my sub-tiles and the costliest of them
        k = i32(0)
        mine, cmx = i32(0), i32(0)
        while k < CH:
            n = n16_of(rsid, t0 + k, nt, M)
            j = i32(0)
            while j < S:  # the tile's sub-tiles (those behind its real blocks: none, cost 0)
                c = cost_nb(fx.max(i32(0), fx.min(hb, n - j * hb)), top)[0]
                mine = mine + c
                cmx = fx.max(cmx, c)
                j = j + i32(1)
            k = k + i32(1)
        bef2, tot2, mx2 = psum4(L, tid, [mine, cmx, i32(0), i32(0)])
        before, C, cmax = bef2[0], tot2[0], mx2[1]
        same = ntl * cmax == C
        near = ZC.near_equal(ntl, C, cmax, FLAT, i32).select(i32(2), i32(0))
        flat = ZC.flat_rule(ntl, i32(U), g, C, cmax, FLAT, fx.max, fx.min, i32)
        C = flat.select(ntl, C)
        cmax = flat.select(i32(1), cmax)
        ge = ZC.workers(g, C, cmax, i32(U), fx.max, fx.min, i32)
        Cd = fx.max(C, i32(1))
        z = tid == i32(0)
        bst(fx.Vector.from_elements([ge, g, flat.select(i32(1), i32(0)) | near | (lv << i32(4)) | (ntl << i32(8)), C], fx.Int32), rc, z.select(i32(0), i32(OOB)), AUXF)
        bst(ntl * i32(U), rc, z.select((i32(CUT_HDR) + ge) * i32(4), i32(OOB)), AUXF)
        bst(i32(0), rc, (z & (ntl == i32(0))).select(i32(CUT_HDR * 4), i32(OOB)), AUXF)
        NW = (cmax * ge) // Cd + i32(1)
        P = flat.select(cb, before)
        lt = cb
        tlt = two + nt * S * i32(2)
        k = i32(0)
        while k < CH:
            t = t0 + k
            n = n16_of(rsid, t, nt, M)
            j = i32(0)
            while j < S:  # the tile's sub-tiles
                nb = fx.max(i32(0), fx.min(hb, n - j * hb))
                ok = nb > i32(0)
                c, sk = cost_nb(nb, top)
                c = flat.select(ok.select(i32(1), i32(0)), c)
                th = same.select(i32(0), ZC.snap_dist(C, ge, sk, SNAP_S, fx.min, i32))
                lo, hi = ZC.cdiv(P * ge, Cd, i32), ZC.cdiv((P + c) * ge, Cd, i32)
                a_lo, a_hi = i32(-1), i32(-1)
                i = i32(0)
                while i < NW:
                    w = lo + i
                    inw = ok & (w < hi)
                    a = ZC.cut_in_tile(w * C - P * ge, fx.max(c, i32(1)), ge, i32(U), th, sel, i32)
                    bst(lt * i32(U) + a, rc, inw.select((i32(CUT_HDR) + w) * i32(4), i32(OOB)), AUXF)
                    a_lo = (inw & (i == i32(0))).select(a, a_lo)
                    a_hi = inw.select(a, a_hi)
                    i = i + i32(1)
                wf = (a_lo == i32(0)).select(lo, lo - i32(1))
                wl = (a_hi == i32(U)).select(hi - i32(2), hi - i32(1))
                bst(fx.Vector.from_elements([lt, wf | ((wl - wf + i32(1)) << i32(TW_SH))], fx.Int32), rc, ok.select((two + (t * S + j) * i32(2)) * i32(4), i32(OOB)), AUXF)
                bst((t * i32(nm) + j * hb) | (nb << i32(24)), rc, ok.select((tlt + lt) * i32(4), i32(OOB)), AUXF)
                P = P + c
                lt = lt + ok.select(i32(1), i32(0))
                j = j + i32(1)
            k = k + i32(1)

    # ---- the one-launch plan (ZMoeConfig.plan_one): the sorter and this tail as ONE kernel; workgroup e < E =
    #      expert e, workgroup E = the cut table.  LDS: [0, P1_S1) the cut table's scratch; P1_S1 / P1_S1B / P1_S2 the
    #      cells of the sums over the lanes; P1_X the poll word; P1_TN the tile table (the table workgroup); P1_MESH a
    #      byte per token (a lane reads only the cells it wrote).
    LB = BM.bit_length() - 1
    EX, MWX = cfg.E, mask_words(cfg.E)
    # cfg.hot_even (kernel/cut.py hot_even): a call that takes the aligned grid lays the rows of an expert with
    # several tiles evenly over them.  Only in a build whose tiles are of near-equal cost whatever their blocks are.
    HOTP = ONE and cfg.HOT and ZC.hot_ok(nm, U, model)
    HOT_S = ZC.hot_shift(BM)
    P1_DEADLINE = int((cfg.deadline_s if p1dead is None else p1dead) * TICKS_PER_S)
    P1S = fx.struct(type("PlanOneShared", (), {"__annotations__": {"buf": fx.Array[fx.Int8, P1_LDS, 16]}})) if ONE else None
    # A token that names an expert in several slots gets ONE row (dup_check then has the call computed again): here the
    # LAST such slot, for every M.  FlyDSL's sorter gives it to the slot whose store to the token's cell lands last:
    # the last slot in its one-kernel path (LDS stores), but in its other paths (byte stores of several lanes of one
    # instruction to one address) a slot that depends on the slot pair and on the path (measured: K 8, P0v2: the first
    # of two slots in the same half of the 8, else the last; four-kernel path: another pattern).
    # That is the only place where a buffer of this plan can differ from the sorter's, and only for such a token.

    @flyc.jit
    def p1_skew(tid):  # debug build (p1skew): the wavefronts of the mask sleep
        ts0 = now()
        while (((i32(p1skew[0] if p1skew else 0) >> uni(tid // i32(64))) & i32(1)) != i32(0)) & ((now() - ts0) < fx.Int64((p1skew[1] if p1skew else 0) * (TICKS_PER_S // 1_000_000))):
            rocdl.s_sleep(1)

    def p1_bar(tid, site=0):
        if not (len(p1skew) > 2 and site == p1skew[2]):  # (p1skew = (mask, us, site): calibration of the skew scan: the barrier of that site is LEFT OUT)
            gpu.barrier()
        if p1skew:
            p1_skew(tid)

    def p1_sum(L, tid, x, y=None, ymax=False):
        """x (y): a value per lane (>= 0) -> (sum of x over the lanes in front of mine, sum of x over all 256 lanes[, the
        sum (ymax: the largest) of y over all lanes]): groups of 16 lanes, then the 16 group cells; two LDS round trips
        (as prefix_sum of the token plan)."""
        g16, r = tid // i32(16), tid % i32(16)
        lds_st(L, i32(P1_S1) + tid * i32(4), x)
        if y is not None:
            lds_st(L, i32(P1_S1B) + tid * i32(4), y)
        wait_lgkm0()
        p1_bar(tid)
        grp = [fx.Vector(lds_ld(L + g16 * i32(64), P1_S1 + q * 16, v4i(), 16)) for q in range(4)]
        gry = [fx.Vector(lds_ld(L + g16 * i32(64), P1_S1B + q * 16, v4i(), 16)) for q in range(4 if y is not None else 0)]
        pre, tot, ty = i32(0), i32(0), i32(0)
        for c in range(16):
            v_ = i32(grp[c // 4][c % 4])
            tot = tot + v_
            pre = pre + (i32(c) < r).select(v_, i32(0))
            if y is not None:
                ty = fx.max(ty, i32(gry[c // 4][c % 4])) if ymax else ty + i32(gry[c // 4][c % 4])
        cell = (r == i32(0)).select(L + i32(P1_S2) + g16 * i32(8), L + i32(P1_DUMP) + tid * i32(16))
        lds_st(cell, 0, tot)
        if y is not None:
            lds_st(cell, 4, ty)
        wait_lgkm0()
        p1_bar(tid, 2)
        tots = [fx.Vector(lds_ld(L, P1_S2 + q * 16, v4i(), 16)) for q in range(8)]
        all_, ay = i32(0), i32(0)
        for c in range(16):
            v_ = i32(tots[c // 2][(c % 2) * 2])
            all_ = all_ + v_
            pre = pre + (i32(c) < g16).select(v_, i32(0))
            if y is not None:
                w_ = i32(tots[c // 2][(c % 2) * 2 + 1])
                ay = fx.max(ay, w_) if ymax else ay + w_
        wait_lgkm0()  # my reads are done before the scratch is written again (the next writer stands behind a barrier)
        return (pre, uni(all_)) if y is None else (pre, uni(all_), uni(ay))

    def p1_ids(rid, t, ok):  # the K expert ids of token t (not ok: zeros)
        if K % 4 == 0:
            vs = [fx.Vector(bld(rid, ok.select(t * i32(K * 4) + i32(q * 16), i32(OOB)), v4i())) for q in range(K // 4)]
            return [i32(vs[s_ // 4][s_ % 4]) for s_ in range(K)]
        return [i32(bld(rid, ok.select((t * i32(K) + i32(s_)) * i32(4), i32(OOB)), T.i32)) for s_ in range(K)]  # (a 16 B load of the last token would reach behind the resource)

    @flyc.jit
    def p1_scan(L, tid, e, nit, M, rid):
        """Step 1.  Lane l, iteration i: the tokens 1024 i + 4 l ..+4.  The slot (+ 1) of the token that names expert e,
        0: none, goes to the token's byte at P1_MESH (a token that names it twice: its last such slot)
        -> per lane (rows of the expert among its tokens, a token of mine names the expert twice).
        (The cost is the id loads: E workgroups each read all M K ids; measured: 16 tokens per lane and iteration
        is not faster, 4.7 microseconds for any M up to 4096 against 1.3 at M 512.)"""
        for it_, sc in range(i32(0), nit, i32(1), init=[i32(0), i32(0)]):
            cnt_, dup_ = sc[0], sc[1]
            ts = [i32(it_) * i32(1024) + tid * i32(4) + i32(q) for q in range_constexpr(4)]
            idq = [p1_ids(rid, ts[q], ts[q] < M) for q in range_constexpr(4)]  # all loads issued, then the compares
            cell = i32(0)
            for q in range_constexpr(4):
                val, hits = i32(0), i32(0)
                for s_ in range_constexpr(K):
                    h = (ts[q] < M) & (idq[q][s_] == e)
                    val = h.select(i32(s_ + 1), val)
                    hits = hits + h.select(i32(1), i32(0))
                cell = cell | (val << i32(8 * q))
                cnt_ = cnt_ + (val != i32(0)).select(i32(1), i32(0))
                dup_ = dup_ | (hits > i32(1)).select(i32(1), i32(0))
            lds_st(L, i32(P1_MESH) + (i32(it_) * i32(256) + tid) * i32(4), cell)
            rs_ = yield [cnt_, dup_]
        return rs_[0], rs_[1]

    @flyc.jit
    def p1_wait(L, tid, rpc, pep):
        """Step 2: poll the E count lines (lane = expert; one 8 B load: flag, count) until every flag holds this plan's
        epoch, as the reducers poll the done flags -> (0: all counts are published; 1: deadline, the rows of the lane's
        expert).  A count is stored and acknowledged before its flag is: a load that sees the flag sees the count."""
        pend, cv, late = i32(1), i32(0), i32(0)
        t0 = now()
        if const_expr(len(p1skew) > 3):  # debug build (p1skew = (mask, us, site, 1)): the wavefronts of the mask enter the wait `us` behind their clock read
            p1_skew(tid)
        # the clock read (deadline) also keeps the poll load inside the loop (LLVM moves a pure load out of a loop that
        # clobbers no memory).  The deadline is decided ONCE per workgroup: lane 0's clock, through LDS next to the poll
        # word and read by every wavefront behind the same barrier.  (p1uni = False, tests: each wavefront's own clock.)
        while (pend != i32(0)) & ((late == i32(0)) if p1uni else ((now() - t0) < fx.Int64(P1_DEADLINE))):
            if tid == i32(0):
                lds_st(L, i32(P1_X), i32(0))
                if const_expr(p1uni):
                    lds_st(L, i32(P1_X + 4), ((now() - t0) < fx.Int64(P1_DEADLINE)).select(i32(0), i32(1)))
            wait_lgkm0()
            p1_bar(tid)
            fc = fx.Vector(bld(rpc, (tid < i32(EX)).select(tid * i32(P1_STRIDE), i32(OOB)), T.vec(2, T.i32), AUXF))
            cv = i32(fc[1])
            if (tid < i32(EX)) & (i32(fc[0]) != pep):
                lds_st(L, i32(P1_X), i32(1))
            wait_lgkm0()
            p1_bar(tid)
            pend = uni(lds_ld(L, i32(P1_X)))
            if const_expr(p1uni):
                late = uni(lds_ld(L, i32(P1_X + 4)))
            p1_bar(tid)  # every wavefront has read the poll word before lane 0 clears it for the next round
            if pend != i32(0):
                rocdl.s_sleep(1)
        return (pend | late) if p1uni else pend, cv

    def hot_call(nt, g, ha):
        """cfg.hot_even: 1: the compute launch behind this plan takes the aligned grid (ha: it runs the rule's grid; nt tiles
        on a grid of g: the grid rule of compile_zmoe, kernel/cut.py hot_aligned), so this plan lays hot experts evenly; else 0."""
        return uni(ZC.hot_aligned(nt, g, ha, U, cfg.CUS, cfg.SEAM, sel, i32).select(i32(1), i32(0)))

    @flyc.jit
    def p1_table(L, tid, cv, pre, pad, tot, cmx, M, g, sorted_ids, num_valid, cuts, hnt=None, ha=None):
        """Step 4 (the table workgroup).  Lane = expert: cv rows, pre padded rows in front of it, pad its padded rows; tot all
        padded rows, cmx the most of one expert.  num_valid; the real 16-row blocks of every tile -> P1_TN; the cut table.
        hnt, ha (cfg.hot_even: the tiles of the line; the launch runs the rule's grid): in a call that lays hot experts
        evenly (hot_call) the tiles of an expert with several have cv // tiles rows, the first cv % tiles of them one more."""
        bst(fx.Vector.from_elements([tot, M], fx.Int32), rsrc(num_valid, 8), (tid == i32(0)).select(i32(0), i32(OOB)), AUXF)
        first, ntl = pre >> i32(LB), pad >> i32(LB)
        if const_expr(hnt is not None):
            hev, hq, hr = i32(0), i32(0), i32(0)
            if cmx > i32(BM):  # an expert has several tiles (wave-uniform; else nothing of this runs) ...
                if hot_call(hnt, g, ha) != i32(0):  # ... and the call is aligned
                    hev = ((ntl >= i32(2)) & (ntl <= i32(ZC.HOT_KMAX))).select(i32(1), i32(0))
                    hq = ZC.hot_quot(cv, ntl, BM, sel, i32)
                    hr = cv - hq * ntl
        j = i32(0)
        while j < (cmx >> i32(LB)):  # tile j of every expert that has one
            rows = fx.min(i32(BM), cv - j * i32(BM))
            if const_expr(hnt is not None):
                rows = (hev != i32(0)).select(hq + (j < hr).select(i32(1), i32(0)), rows)
            lds_st((j < ntl).select(L + i32(P1_TN) + (first + j) * i32(4), L + i32(P1_DUMP) + tid * i32(16)), 0, (rows + i32(15)) >> i32(4))
            j = j + i32(1)
        wait_lgkm0()
        p1_bar(tid)
        if const_expr(cfg.fit):
            cut_table_fit(L, tid, tot, M, g, sorted_ids, cuts)
        else:
            cut_table(L, tid, tot, M, g, sorted_ids, cuts)

    @flyc.jit
    def p1_scatter(L, tid, nit, start, rtw, rsid, rsw, rrm):
        """Step 3: the expert's rows, in token order, from its first row `start`: 1024 tokens per iteration, a lane's
        rows behind those of the lanes in front of it (prefix sum over the lanes)."""
        for it_, sp in range(i32(0), nit, i32(1), init=[start]):
            pos0 = sp[0] if isinstance(sp, (list, tuple)) else sp
            word = i32(lds_ld(L, i32(P1_MESH) + (i32(it_) * i32(256) + tid) * i32(4)))
            xs = [word.shrui(i32(8 * q)) & i32(0xFF) for q in range_constexpr(4)]
            hs = [xs[q] != i32(0) for q in range_constexpr(4)]
            myc = i32(0)
            for q in range_constexpr(4):
                myc = myc + hs[q].select(i32(1), i32(0))
            ro = [(i32(it_) * i32(1024) + tid * i32(4) + i32(q)) * i32(K) + xs[q] - i32(1) for q in range_constexpr(4)]  # the route: token K + slot
            wv = [bld(rtw, hs[q].select(ro[q] * i32(4), i32(OOB)), T.i32) for q in range_constexpr(4)]  # (in flight during the sum)
            ex, bt = p1_sum(L, tid, myc)
            p = pos0 + ex
            for q in range_constexpr(4):
                off = hs[q].select(p * i32(4), i32(OOB))
                bst(((xs[q] - i32(1)) << i32(24)) | (i32(it_) * i32(1024) + tid * i32(4) + i32(q)), rsid, off)
                bst(wv[q], rsw, off)
                bst(p, rrm, hs[q].select(ro[q] * i32(4), i32(OOB)))
                p = p + hs[q].select(i32(1), i32(0))
            rp_ = yield [pos0 + bt]
        return rp_

    @flyc.jit
    def p1_fill(tid, e, start, cnt, M, rsid, rsw, rse):
        """The padding rows of the expert's last tile (token id M, slot K, weight 0) and the expert's tiles in sorted_e."""
        pad = ((cnt + i32(BM - 1)) >> i32(LB)) << i32(LB)
        off = (tid < (pad - cnt)).select((start + cnt + tid) * i32(4), i32(OOB))
        bst(i32(K << 24) | M, rsid, off)
        bst(i32(0), rsw, off)
        ft, ntl = start >> i32(LB), pad >> i32(LB)
        j = i32(0)
        while j < ntl:
            bst(e, rse, ((j + tid) < ntl).select((ft + j + tid) * i32(4), i32(OOB)))
            j = j + i32(256)

    # ---- cfg.hot_even: the expert workgroup of a build that can lay a hot expert's rows evenly over its tiles.
    @flyc.jit
    def p1_scatter_h(L, tid, nit, start, kk, inv, rtw, rsid, rsw, rrm):
        """p1_scatter for an expert that lays its rows evenly: row r of the expert (token order) goes to row r // kk of its
        tile r % kk (inv: kernel/cut.py hot_inv of its kk tiles)."""
        for it_, sp in range(i32(0), nit, i32(1), init=[i32(0)]):
            pos0 = sp[0] if isinstance(sp, (list, tuple)) else sp
            word = i32(lds_ld(L, i32(P1_MESH) + (i32(it_) * i32(256) + tid) * i32(4)))
            xs = [word.shrui(i32(8 * c_)) & i32(0xFF) for c_ in range_constexpr(4)]
            hs = [xs[c_] != i32(0) for c_ in range_constexpr(4)]
            myc = i32(0)
            for c_ in range_constexpr(4):
                myc = myc + hs[c_].select(i32(1), i32(0))
            ro = [(i32(it_) * i32(1024) + tid * i32(4) + i32(c_)) * i32(K) + xs[c_] - i32(1) for c_ in range_constexpr(4)]  # the route: token K + slot
            wv = [bld(rtw, hs[c_].select(ro[c_] * i32(4), i32(OOB)), T.i32) for c_ in range_constexpr(4)]  # (in flight during the sum)
            ex, bt = p1_sum(L, tid, myc)
            rq, rj = ZC.hot_div(pos0 + ex, kk, inv, HOT_S, i32)  # my first row of this iteration: (row inside the tile, tile)
            for c_ in range_constexpr(4):
                p = start + rj * i32(BM) + rq
                off = hs[c_].select(p * i32(4), i32(OOB))
                bst(((xs[c_] - i32(1)) << i32(24)) | (i32(it_) * i32(1024) + tid * i32(4) + i32(c_)), rsid, off)
                bst(wv[c_], rsw, off)
                bst(p, rrm, hs[c_].select(ro[c_] * i32(4), i32(OOB)))
                rj = rj + hs[c_].select(i32(1), i32(0))  # the next row: the next tile, behind the last one the next row of the first
                wrap = rj >= kk
                rj = wrap.select(i32(0), rj)
                rq = rq + wrap.select(i32(1), i32(0))
            rp_ = yield [pos0 + bt]
        return rp_

    @flyc.jit
    def p1_fill_h(tid, e, start, kk, hq, hr, M, rsid, rsw, rse):
        """p1_fill for an expert that lays its rows evenly (kk tiles of hq rows, the first hr of them one more): the padding
        rows behind the rows of EVERY tile, and the expert's tiles in sorted_e."""
        i = i32(0)
        while i < kk:
            rows = hq + (i < hr).select(i32(1), i32(0))
            off = ((tid >= rows) & (tid < i32(BM))).select((start + i * i32(BM) + tid) * i32(4), i32(OOB))
            bst(i32(K << 24) | M, rsid, off)
            bst(i32(0), rsw, off)
            i = i + i32(1)
        ft = start >> i32(LB)
        j = i32(0)
        while j < kk:
            bst(e, rse, ((j + tid) < kk).select((ft + j + tid) * i32(4), i32(OOB)))
            j = j + i32(256)

    @flyc.jit
    def p1_expert_h(L, tid, bid, cnt, start, hnt, g, ha, M, topk_w, rsid, rsw, rse, rmeta, dbg):
        """An expert workgroup of a hot_even build behind its first row: its rows and its padding (hnt: the tiles of the
        line; ha: the launch runs the rule's grid).  An expert of ONE tile (every expert of a balanced or uniform call)
        runs the code of the build without the flag behind one compare; one of several tiles asks whether the call is
        aligned (hot_call) and lays its rows evenly, or (not aligned, more than HOT_KMAX tiles) as the sorter does."""
        kk = (cnt + i32(BM - 1)) >> i32(LB)  # my expert's tiles (wave-uniform)
        hev = i32(0)
        if (kk >= i32(2)) & (kk <= i32(ZC.HOT_KMAX)):
            hev = hot_call(hnt, g, ha)
        if hev != i32(0):
            inv = ZC.hot_inv(kk, HOT_S, i32)
            hq = ZC.hot_div(cnt, kk, inv, HOT_S, i32)[0]
            p1_scatter_h(L, tid, (M + i32(1023)) >> i32(10), start, kk, inv, rsrc(topk_w, M * i32(K * 4)), rsid, rsw, rsrc(rmeta, M * i32(K * 4)))
            p1_stamp(dbg, bid, tid, 6)
            p1_fill_h(tid, bid, start, kk, hq, cnt - hq * kk, M, rsid, rsw, rse)
        else:
            p1_scatter(L, tid, (M + i32(1023)) >> i32(10), start, rsrc(topk_w, M * i32(K * 4)), rsid, rsw, rsrc(rmeta, M * i32(K * 4)))
            p1_stamp(dbg, bid, tid, 6)
            p1_fill(tid, bid, start, cnt, M, rsid, rsw, rse)

    # ---- plan_one AND lock_on: the lock rule INSIDE the one launch.  Every workgroup has the experts' rows per lane
    #      behind the flag wait (what the lock sorter reads from the sorter's workspace) and evaluates the rule from
    #      them (compile_lock_sort's rule_c, its scans and LDS cells: [0, LK.END) of this kernel's LDS, which is the cut
    #      table's scratch and free until the table is made).  An expert workgroup then lays its rows as the lock sorter
    #      does (a hot expert's row to (piece, row inside the piece)); the table workgroup writes the row count and the
    #      rule's words, the real 16-row blocks of every tile of the LOCK line into the tile table, and the cut table
    #      with cut_table_lock.  Same buffers as the lock sorter + lock tail leave, word for word.
    FUSE = ONE and cfg.LOCK
    LK = compile_lock_sort(cfg, model, parts=True) if FUSE else None

    @flyc.jit
    def p1_scatter_lk(L, tid, nit, hot, tb, q, m, rtw, rsid, rsw, rrm):
        """p1_scatter for a lock_on build: row r of the expert (token order) goes to (piece, row inside the piece) of a
        hot expert (kernel/cut.py lock_piece), to row r of its tiles else; tb: the line index of its first tile."""
        for it_, sp in range(i32(0), nit, i32(1), init=[i32(0)]):
            pos0 = sp[0] if isinstance(sp, (list, tuple)) else sp
            word = i32(lds_ld(L, i32(P1_MESH) + (i32(it_) * i32(256) + tid) * i32(4)))
            xs = [word.shrui(i32(8 * c_)) & i32(0xFF) for c_ in range_constexpr(4)]
            hs = [xs[c_] != i32(0) for c_ in range_constexpr(4)]
            myc = i32(0)
            for c_ in range_constexpr(4):
                myc = myc + hs[c_].select(i32(1), i32(0))
            ro = [(i32(it_) * i32(1024) + tid * i32(4) + i32(c_)) * i32(K) + xs[c_] - i32(1) for c_ in range_constexpr(4)]  # the route: token K + slot
            wv = [bld(rtw, hs[c_].select(ro[c_] * i32(4), i32(OOB)), T.i32) for c_ in range_constexpr(4)]  # (in flight during the sum)
            ex, bt = p1_sum(L, tid, myc)
            r = pos0 + ex
            for c_ in range_constexpr(4):
                pi, pr = ZC.lock_piece(r, q, m, i32, sel, fx.max)
                p = hot.select((tb + pi) * i32(BM) + pr, tb * i32(BM) + r)
                off = hs[c_].select(p * i32(4), i32(OOB))
                bst(((xs[c_] - i32(1)) << i32(24)) | (i32(it_) * i32(1024) + tid * i32(4) + i32(c_)), rsid, off)
                bst(wv[c_], rsw, off)
                bst(p, rrm, hs[c_].select(ro[c_] * i32(4), i32(OOB)))
                r = r + hs[c_].select(i32(1), i32(0))
            rp_ = yield [pos0 + bt]
        return rp_

    @flyc.jit
    def p1_lock_go(L, tid, bid, cv, M, g, topk_w, sorted_ids, sorted_w, sorted_e, num_valid, rmeta, cuts):
        """Behind the flag wait of a lock_on build, a call in which the rule may lock (p1_lock: go).  cv: lane = expert, its rows."""
        cnt, base, kf, kh, ntl, sj1, C0, nt0, cmax0, fl, hc, cc = LK.rule_c(L, tid, cv, g, i32(1))
        tot = ntl * i32(BM)
        if bid == i32(EX):  # the table workgroup: row count, the rule's words (kernel/cut.py LOCK_W), tile table, cut table
            z = tid == i32(0)
            rnv = rsrc(num_valid, 64)
            bst(fx.Vector.from_elements([tot, M], fx.Int32), rnv, z.select(i32(0), i32(OOB)), AUXF)
            words = [kh, sj1, C0, nt0, cmax0, fl, hc, cc, ntl]
            for w_ in range_constexpr(len(words)):
                bst(words[w_], rnv, z.select(i32((ZC.LOCK_W + w_) * 4), i32(OOB)), AUXF)
            nb, tl, _c0, _c1 = ZC.lock_expert(cnt, LK.CBT, nm, sel, i32)
            hot = kf > i32(0)
            q, m = ZC.lock_split(nb, kf, fx.max, i32)
            ntb = hot.select(kf, tl)  # the lane's expert on the line: its pieces, or its tiles in the default plan
            nmx = LK.wscan(L, tid, (), (), [ntb])[2][0]
            j = i32(0)
            while j < nmx:  # tile j of every expert that has one: a piece's blocks, a cold tile's real blocks
                blk = hot.select(q + (j < m).select(i32(1), i32(0)), (fx.min(i32(BM), cnt - j * i32(BM)) + i32(15)) >> i32(4))
                lds_st((j < ntb).select(L + i32(P1_TN) + (base + j) * i32(4), L + i32(P1_DUMP) + tid * i32(16)), 0, blk)
                j = j + i32(1)
            wait_lgkm0()
            LK.bar(tid)
            cut_table_lock(L, tid, tot, M, g, sorted_ids, cuts, kh)
        else:  # an expert: the record of lane `block id`, then its rows as the lock sorter lays them
            lds_st(L, i32(LK.REC) + tid * i32(16), fx.Vector.from_elements([cnt, base, kf, i32(0)], fx.Int32), 16)
            wait_lgkm0()
            LK.bar(tid)
            rec = fx.Vector(lds_ld(L + bid * i32(16), LK.REC, v4i(), 16))
            cb_, tb, kb = uni(rec[0]), uni(rec[1]), uni(rec[2])
            wait_lgkm0()
            nbb, tlb, _c2, _c3 = ZC.lock_expert(cb_, LK.CBT, nm, sel, i32)
            hot = kb > i32(0)
            q, m = ZC.lock_split(nbb, kb, fx.max, i32)
            rsid, rsw, rse = rsrc(sorted_ids, tot * i32(4)), rsrc(sorted_w, tot * i32(4)), rsrc(sorted_e, ntl * i32(4))
            ntb = hot.select(kb, tlb)
            j = i32(0)
            while j < ntb:  # the expert of my tiles
                bst(bid, rse, ((j + tid) < ntb).select((tb + j + tid) * i32(4), i32(OOB)))
                j = j + i32(256)
            p1_scatter_lk(L, tid, (M + i32(1023)) >> i32(10), hot, tb, q, m, rsrc(topk_w, M * i32(K * 4)), rsid, rsw, rsrc(rmeta, M * i32(K * 4)))
            # padding rows: behind the rows of every piece (hot), behind the rows of the last tile (cold)
            npc = hot.select(kb, (cb_ > i32(0)).select(i32(1), i32(0)))
            i = i32(0)
            while i < npc:
                blk = q + (i < m).select(i32(1), i32(0))
                rows = hot.select((i == kb - i32(1)).select(cb_ - i32(16) * (nbb - blk), i32(16) * blk), cb_ - i32(BM) * (tlb - i32(1)))
                tile = hot.select(tb + i, tb + tlb - i32(1))
                off = ((tid >= rows) & (tid < i32(BM))).select((tile * i32(BM) + tid) * i32(4), i32(OOB))
                bst(i32(K << 24) | M, rsid, off)
                bst(i32(0), rsw, off)
                i = i + i32(1)

    @flyc.jit
    def p1_lock(L, tid, bid, cnt, cv, M, g, topk_w, sorted_ids, sorted_w, sorted_e, num_valid, rmeta, cuts, ha=None, dbg=None):
        """Behind the flag wait of a lock_on build.  cv: lane = expert, its rows; cnt: the rows of my expert.
        ONE scan over the experts gives the rule's first decision (LK.go_of: a target in range where the default plan
        cuts by work) and everything the default plan needs: the tiles in front of every lane and in front of my expert,
        the tiles of the line, the most tiles of one expert.  Not go (balanced and uniform routing, a share below one
        16-row block or above a full tile: the rule keeps the default plan whatever the rows are): the path of the build
        without lock_on (p1_table / p1_scatter / p1_fill) and the rule's words; the buffers are the lock path's word for
        word (cut_table_lock with kh = 0 is cut_table).  go: the rule and the lock line (p1_lock_go).
        Run in every call, the rule's path cost 1.0 microseconds more plan time than the build without lock_on in
        calls whose plan is the same (measured): hence the first decision."""
        _nb, tl, cost, cmx = ZC.lock_expert(cv, LK.CBT, nm, sel, i32)
        pre1, all1, mx1 = LK.wscan(L, tid, [tl], [cost, (tid < bid).select(tl, i32(0))], [cmx, tl])
        nt0, C0, tb0, cmax0, tlx = all1[0], all1[1], all1[2], mx1[0], mx1[1]
        go, fl = LK.go_of(nt0, C0, cmax0, g)
        if go:
            p1_lock_go(L, tid, bid, cv, M, g, topk_w, sorted_ids, sorted_w, sorted_e, num_valid, rmeta, cuts)
        else:
            tot = nt0 * i32(BM)
            if bid == i32(EX):  # table workgroup: the rule's words (no hot rank, no target), then the default plan's table
                z = tid == i32(0)
                rnv = rsrc(num_valid, 64)
                words = [i32(0), i32(0), C0, nt0, cmax0, fl, i32(0), i32(0), nt0]  # (kernel/cut.py LOCK_W: kh, target + 1, C0, tiles, costliest, flags, hot cost, cold cost, tiles of the line)
                for w_ in range_constexpr(len(words)):
                    bst(words[w_], rnv, z.select(i32((ZC.LOCK_W + w_) * 4), i32(OOB)), AUXF)
                if const_expr(HOTP):  # cfg.hot_even: the rule keeps the default plan; an aligned call lays its hot experts evenly
                    p1_table(L, tid, cv, pre1[0] * i32(BM), tl * i32(BM), tot, tlx * i32(BM), M, g, sorted_ids, num_valid, cuts, nt0, ha)
                else:
                    p1_table(L, tid, cv, pre1[0] * i32(BM), tl * i32(BM), tot, tlx * i32(BM), M, g, sorted_ids, num_valid, cuts)
            else:  # an expert: its first row = the padded rows of the experts in front of it
                start = tb0 * i32(BM)
                rsid, rsw = rsrc(sorted_ids, tot * i32(4)), rsrc(sorted_w, tot * i32(4))
                if const_expr(HOTP):
                    p1_expert_h(L, tid, bid, cnt, start, nt0, g, ha, M, topk_w, rsid, rsw, rsrc(sorted_e, nt0 * i32(4)), rmeta, dbg)
                else:
                    p1_scatter(L, tid, (M + i32(1023)) >> i32(10), start, rsrc(topk_w, M * i32(K * 4)), rsid, rsw, rsrc(rmeta, M * i32(K * 4)))
                    p1_fill(tid, bid, start, cnt, M, rsid, rsw, rsrc(sorted_e, nt0 * i32(4)))

    def p1_stamp(dbg, bid, tid, slot):  # debug build (p1kt): the clock into slot `slot` of the workgroup's record
        if p1kt:
            bst(fx.Int32(now() & fx.Int64(0xFFFFFFFF)), rsrc(dbg, i32((EX + 1) * 32)), (tid == i32(0)).select((bid * i32(8) + i32(slot)) * i32(4), i32(OOB)))

    @flyc.jit
    def p1_rest(L, tid, bid, cnt, M, g, pep, topk_w, sorted_ids, sorted_w, sorted_e, num_valid, rmeta, cuts, flags, rpc, dbg, ha=None):
        z = tid == i32(0)
        late, cv = p1_wait(L, tid, rpc, pep)
        p1_stamp(dbg, bid, tid, 3)
        if late == i32(0):
            # lane = expert: its rows, padded to whole tiles
            cv = (tid < i32(EX)).select(cv, i32(0))
            if const_expr(FUSE and HOTP):  # ... AND hot_even: where the rule keeps the default plan, an aligned call lays its hot experts evenly
                p1_lock(L, tid, bid, cnt, cv, M, g, topk_w, sorted_ids, sorted_w, sorted_e, num_valid, rmeta, cuts, ha, dbg)
            elif const_expr(FUSE):  # plan_one AND lock_on: the lock rule, the lock line (or, where the rule cannot lock, the default path)
                p1_lock(L, tid, bid, cnt, cv, M, g, topk_w, sorted_ids, sorted_w, sorted_e, num_valid, rmeta, cuts)
            elif const_expr(HOTP):  # cfg.hot_even: as below; a call that takes the aligned grid lays its hot experts evenly
                pad = ((cv + i32(BM - 1)) >> i32(LB)) << i32(LB)
                if bid == i32(EX):  # the table workgroup
                    pre, tot, cmx = p1_sum(L, tid, pad, pad, True)
                    p1_stamp(dbg, bid, tid, 4)
                    p1_table(L, tid, cv, pre, pad, tot, cmx, M, g, sorted_ids, num_valid, cuts, tot >> i32(LB), ha)
                    p1_stamp(dbg, bid, tid, 5)
                else:  # an expert: its first row = the padded rows of the experts in front of it
                    tot, start = p1_sum(L, tid, pad, (tid < bid).select(pad, i32(0)))[1:]
                    p1_stamp(dbg, bid, tid, 4)
                    rsid, rsw = rsrc(sorted_ids, tot * i32(4)), rsrc(sorted_w, tot * i32(4))
                    p1_expert_h(L, tid, bid, cnt, start, tot >> i32(LB), g, ha, M, topk_w, rsid, rsw, rsrc(sorted_e, (tot >> i32(LB)) * i32(4)), rmeta, dbg)
            else:
                pad = ((cv + i32(BM - 1)) >> i32(LB)) << i32(LB)
                if bid == i32(EX):  # the table workgroup
                    pre, tot, cmx = p1_sum(L, tid, pad, pad, True)
                    p1_stamp(dbg, bid, tid, 4)
                    p1_table(L, tid, cv, pre, pad, tot, cmx, M, g, sorted_ids, num_valid, cuts)
                    p1_stamp(dbg, bid, tid, 5)
                else:  # an expert: its first row = the padded rows of the experts in front of it
                    tot, start = p1_sum(L, tid, pad, (tid < bid).select(pad, i32(0)))[1:]
                    p1_stamp(dbg, bid, tid, 4)
                    rsid, rsw = rsrc(sorted_ids, tot * i32(4)), rsrc(sorted_w, tot * i32(4))
                    p1_scatter(L, tid, (M + i32(1023)) >> i32(10), start, rsrc(topk_w, M * i32(K * 4)), rsid, rsw, rsrc(rmeta, M * i32(K * 4)))
                    p1_stamp(dbg, bid, tid, 6)
                    p1_fill(tid, bid, start, cnt, M, rsid, rsw, rsrc(sorted_e, (tot >> i32(LB)) * i32(4)))
        else:
            # a count flag was missing at the deadline: the negative epoch into the dup word (ZMoe.status: P1_FAIL), and
            # no rows for the compute launch behind this plan (the table workgroup); ZMoe.finish() plans again with the sorter
            bst(i32(0) - pep, rsrc(flags, i32(8)), z.select(i32(4), i32(OOB)), AUXF)
            bst(fx.Vector.from_elements([i32(0), M], fx.Int32), rsrc(num_valid, 8), (z & (bid == i32(EX))).select(i32(0), i32(OOB)), AUXF)

    def zmoe_plan1(
        topk_ids: fx.Int64, topk_w: fx.Int64, sorted_ids: fx.Int64, sorted_w: fx.Int64, sorted_e: fx.Int64, num_valid: fx.Int64,
        rmeta: fx.Int64, cuts: fx.Int64, mkb: fx.Int64, flags: fx.Int64, pc: fx.Int64,
        M: fx.Int32, g: fx.Int32, stamp: fx.Int32, pep: fx.Int32, dbg: fx.Int64,
    ):  # fmt: skip
        """Workgroup e < E = expert e; workgroup E makes the cut table (grid E + 1; nobody waits for it, so it may start
        when a CU is free).  stamp: the plan's stamp of the duplicate check (0: off); pep: the plan's epoch (> 0, never
        repeated on this op's count lines `pc`); mkb: the expert mask bits; dbg: debug build only (p1kt)."""
        lds = fx.SharedAllocator().allocate(P1S).peek()
        L = fx.Int32(fx.ptrtoint(lds.buf.ptr))
        bid, tid = fx.Int32(gpu.block_id("x")), fx.Int32(gpu.thread_id("x"))
        z = tid == i32(0)
        p1_stamp(dbg, bid, tid, 0)
        mw = uni(bld(rsrc(mkb, i32(MWX * 4)), (bid >> i32(5)) * i32(4), T.i32))  # an expert the mask disables has no rows
        on = (bid < i32(EX)) & (((mw >> (bid & i32(31))) & i32(1)) != i32(0))
        cl, dl = p1_scan(L, tid, bid, on.select((M + i32(1023)) >> i32(10), i32(0)), M, rsrc(topk_ids, M * i32(K * 4)))
        # dup_check: a token names this (enabled) expert twice -> the plan's stamp into the dup word
        bst(stamp, rsrc(flags, i32(8)), ((dl != i32(0)) & (stamp != i32(0))).select(i32(4), i32(OOB)), AUXF)
        p1_stamp(dbg, bid, tid, 1)
        if const_expr(bool(p1skew)):
            p1_skew(tid)
        cnt = p1_sum(L, tid, cl)[1]
        # the count, device-visible (sc1) and acknowledged, then the flag (the table workgroup: beyond the lines, dropped)
        rpc = rsrc(pc, i32(EX * P1_STRIDE))
        bst(cnt, rpc, z.select(bid * i32(P1_STRIDE) + i32(4), i32(OOB)), AUXF)
        rocdl.s_waitcnt(vmcnt=0)
        bst(pep, rpc, z.select(bid * i32(P1_STRIDE), i32(OOB)), AUXF)
        p1_stamp(dbg, bid, tid, 2)
        if const_expr(HOTP):  # cfg.hot_even: bit HOT_AUTO of g says that the compute launch behind this plan runs the rule's grid
            if (cnt != i32(0)) | (bid == i32(EX)):
                p1_rest(L, tid, bid, cnt, M, g & i32(ZC.HOT_AUTO - 1), pep, topk_w, sorted_ids, sorted_w, sorted_e, num_valid, rmeta, cuts, flags, rpc, dbg, (g >> i32(ZC.HOT_AUTO.bit_length() - 1)) & i32(1))
        elif (cnt != i32(0)) | (bid == i32(EX)):  # an expert without rows has nothing more to do
            p1_rest(L, tid, bid, cnt, M, g, pep, topk_w, sorted_ids, sorted_w, sorted_e, num_valid, rmeta, cuts, flags, rpc, dbg)
        p1_stamp(dbg, bid, tid, 7)

    if ONE:
        kargs = list(inspect.signature(zmoe_plan1).parameters)
        kernel = flyc.kernel(name="zmoe_plan1", known_block_size=[256, 1, 1])(zmoe_plan1)

        def launch_one(
            topk_ids: fx.Int64, topk_w: fx.Int64, sorted_ids: fx.Int64, sorted_w: fx.Int64, sorted_e: fx.Int64, num_valid: fx.Int64,
            rmeta: fx.Int64, cuts: fx.Int64, mkb: fx.Int64, flags: fx.Int64, pc: fx.Int64,
            M: fx.Int32, g: fx.Int32, stamp: fx.Int32, pep: fx.Int32, dbg: fx.Int64, grid: fx.Int32, stream: fx.Stream,
        ):  # fmt: skip
            loc = locals()
            kernel(*[loc[k] for k in kargs]).launch(grid=(fx.Int64(grid), 1, 1), block=(256, 1, 1), stream=stream)

        return flyc.jit(launch_one)

    def zmoe_plan(
        sorted_ids: fx.Int64, sorted_e: fx.Int64, num_valid: fx.Int64, rmeta: fx.Int64, emap: fx.Int64, cuts: fx.Int64,
        M: fx.Int32, nmap: fx.Int32, g: fx.Int32,
    ):  # fmt: skip
        lds = fx.SharedAllocator().allocate(PLS).peek()
        bid, tid = fx.Int32(gpu.block_id("x")), fx.Int32(gpu.thread_id("x"))
        p = bid * i32(256) + tid
        nv0 = uni(bld(rsrc(num_valid, 8), 0, T.i32))
        if const_expr(LOCK):  # lock_on: the lock sorter wrote the route -> row table and the tiles' global expert ids: only the cut table is left
            if bid == i32(0):
                cut_table_lock(fx.Int32(fx.ptrtoint(lds.buf.ptr)), tid, nv0, M, g, sorted_ids, cuts, uni(bld(rsrc(num_valid, 64), i32(ZC.LOCK_W * 4), T.i32)))
            return
        sid = i32(bld(rsrc(sorted_ids, nv0 * i32(4)), p * i32(4), T.i32))
        tok = sid & i32(0xFFFFFF)
        slot = (sid >> i32(24)) & i32(0xFF)
        ok = (p < nv0) & (tok < M) & (slot < i32(K))
        bst(p, rsrc(rmeta, M * i32(K * 4)), ok.select((tok * i32(K) + slot) * i32(4), i32(OOB)))
        rse = rsrc(sorted_e, (nv0 // i32(BM)) * i32(4))
        # Memory safety: the compute kernel takes a tile's weights at w + expert id * bytes per expert, so an
        # expert id that is not one (a sorter that left an entry unwritten: its P23 race on a shared GPU) is an address
        # anywhere.  An id outside [0, E) becomes 0 here: the call is then wrong, as it is with any wrong plan, but it
        # cannot read outside the weights.  (Masked sorts: the id goes through the bounded expert map below.)
        raw_e = i32(bld(rse, p * i32(4), T.i32))
        wild = (nmap == i32(0)) & ((raw_e < i32(0)) | (raw_e >= i32(cfg.E)))
        bst(i32(0), rse, wild.select(p * i32(4), i32(OOB)))
        toff = (nmap > i32(0)).select(p * i32(4), i32(OOB))
        local = i32(bld(rse, toff, T.i32))
        bst(i32(bld(rsrc(emap, nmap * i32(4)), local * i32(4), T.i32)), rse, toff)
        if bid == i32(0):
            if const_expr(cfg.fit):
                cut_table_fit(fx.Int32(fx.ptrtoint(lds.buf.ptr)), tid, nv0, M, g, sorted_ids, cuts)
            else:
                cut_table(fx.Int32(fx.ptrtoint(lds.buf.ptr)), tid, nv0, M, g, sorted_ids, cuts)

    def zmoe_plan_bal(
        sorted_ids: fx.Int64, sorted_e: fx.Int64, num_valid: fx.Int64, rmeta: fx.Int64, emap: fx.Int64, cuts: fx.Int64,
        M: fx.Int32, nmap: fx.Int32, g: fx.Int32, bal: fx.Int64, flags: fx.Int64, cap: fx.Int32,
    ):  # fmt: skip
        """The plan tail of a bal_on build: the same, with the weighted cut table (bal: the 8 factors and the feedback
        state, ZC.BAL_WORDS words; flags, cap: the flag buffer and its capacity, for the busy words of bal_fb)."""
        lds = fx.SharedAllocator().allocate(PLS).peek()
        bid, tid = fx.Int32(gpu.block_id("x")), fx.Int32(gpu.thread_id("x"))
        p = bid * i32(256) + tid
        nv0 = uni(bld(rsrc(num_valid, 8), 0, T.i32))
        sid = i32(bld(rsrc(sorted_ids, nv0 * i32(4)), p * i32(4), T.i32))
        tok = sid & i32(0xFFFFFF)
        slot = (sid >> i32(24)) & i32(0xFF)
        ok = (p < nv0) & (tok < M) & (slot < i32(K))
        bst(p, rsrc(rmeta, M * i32(K * 4)), ok.select((tok * i32(K) + slot) * i32(4), i32(OOB)))
        rse = rsrc(sorted_e, (nv0 // i32(BM)) * i32(4))
        raw_e = i32(bld(rse, p * i32(4), T.i32))  # memory safety, as in zmoe_plan above
        wild = (nmap == i32(0)) & ((raw_e < i32(0)) | (raw_e >= i32(cfg.E)))
        bst(i32(0), rse, wild.select(p * i32(4), i32(OOB)))
        toff = (nmap > i32(0)).select(p * i32(4), i32(OOB))
        local = i32(bld(rse, toff, T.i32))
        bst(i32(bld(rsrc(emap, nmap * i32(4)), local * i32(4), T.i32)), rse, toff)
        if bid == i32(0):
            cut_table_bal(fx.Int32(fx.ptrtoint(lds.buf.ptr)), tid, nv0, M, g, sorted_ids, cuts, bal, flags, cap)

    if BAL:
        kargs = list(inspect.signature(zmoe_plan_bal).parameters)
        kernel = flyc.kernel(name="zmoe_plan", known_block_size=[256, 1, 1])(zmoe_plan_bal)

        def launch_bal(
            sorted_ids: fx.Int64, sorted_e: fx.Int64, num_valid: fx.Int64, rmeta: fx.Int64, emap: fx.Int64, cuts: fx.Int64,
            M: fx.Int32, nmap: fx.Int32, g: fx.Int32, bal: fx.Int64, flags: fx.Int64, cap: fx.Int32, grid: fx.Int32, stream: fx.Stream,
        ):  # fmt: skip
            loc = locals()
            kernel(*[loc[k] for k in kargs]).launch(grid=(fx.Int64(grid), 1, 1), block=(256, 1, 1), stream=stream)

        return flyc.jit(launch_bal)

    kargs = list(inspect.signature(zmoe_plan).parameters)
    if not cfg.DUP:  # dup_check off: the plan tail alone
        kernel = flyc.kernel(name="zmoe_plan", known_block_size=[256, 1, 1])(zmoe_plan)

        if LOCK:
            return _lock_launcher(cfg, model, kernel, kargs, False)

        def launch(
            sorted_ids: fx.Int64, sorted_e: fx.Int64, num_valid: fx.Int64, rmeta: fx.Int64, emap: fx.Int64, cuts: fx.Int64,
            M: fx.Int32, nmap: fx.Int32, g: fx.Int32, grid: fx.Int32, stream: fx.Stream,
        ):  # fmt: skip
            loc = locals()
            kernel(*[loc[k] for k in kargs]).launch(grid=(fx.Int64(grid), 1, 1), block=(256, 1, 1), stream=stream)

        return flyc.jit(launch)

    # ZMoeConfig.dup_check: lane p is also route p = (token p // K, slot p % K).  Its token's K ids in one
    # round trip; a route to an enabled expert that an earlier slot of the token names too -> the plan's stamp into
    # the dup word (second dword of the status line).  Compares only: no search, no atomics; every lane that finds
    # one stores the same value.  stamp = 0 (a call whose duplicates the host has merged): nothing is stored.
    E, MW = cfg.E, mask_words(cfg.E)
    plan_body = flyc.jit(zmoe_plan)

    @flyc.jit
    def dup_scan(p, M, topk_ids, mkb, flags, stamp):
        n = M * i32(K)
        rid = rsrc(topk_ids, n * i32(4))
        on = (p < n) & (stamp != i32(0))
        t = p // i32(K)
        s = p - t * i32(K)
        if const_expr(K % 4 == 0):
            vs = [fx.Vector(bld(rid, on.select(t * i32(K * 4) + i32(q * 16), i32(OOB)), v4i())) for q in range_constexpr(K // 4)]
            ids = [i32(vs[s_ // 4][s_ % 4]) for s_ in range_constexpr(K)]
        else:  # (a 16 B load of the last token would reach behind the resource)
            ids = [i32(bld(rid, on.select((t * i32(K) + i32(s_)) * i32(4), i32(OOB)), T.i32)) for s_ in range_constexpr(K)]
        e = ids[0]
        for s_ in range_constexpr(1, K):
            e = (s == i32(s_)).select(ids[s_], e)
        dup = on & (s < i32(0))
        for s_ in range_constexpr(K - 1):
            dup = dup | ((i32(s_) < s) & (ids[s_] == e))
        ok = on & (e >= i32(0)) & (e < i32(E))
        mw = i32(bld(rsrc(mkb, i32(MW * 4)), ok.select((e >> i32(5)) * i32(4), i32(OOB)), T.i32))  # the expert mask bits (all ones without a mask)
        hit = dup & ok & (((mw >> (e & i32(31))) & i32(1)) != i32(0))
        bst(stamp, rsrc(flags, i32(8)), hit.select(i32(4), i32(OOB)), AUXF)

    def zmoe_plan_d(
        sorted_ids: fx.Int64, sorted_e: fx.Int64, num_valid: fx.Int64, rmeta: fx.Int64, emap: fx.Int64, cuts: fx.Int64,
        M: fx.Int32, nmap: fx.Int32, g: fx.Int32, topk_ids: fx.Int64, mkb: fx.Int64, flags: fx.Int64, stamp: fx.Int32,
    ):  # fmt: skip
        dup_scan(fx.Int32(gpu.block_id("x")) * i32(256) + fx.Int32(gpu.thread_id("x")), M, topk_ids, mkb, flags, stamp)
        plan_body(sorted_ids, sorted_e, num_valid, rmeta, emap, cuts, M, nmap, g)

    dargs = list(inspect.signature(zmoe_plan_d).parameters)
    kernel = flyc.kernel(name="zmoe_plan", known_block_size=[256, 1, 1])(zmoe_plan_d)

    if LOCK:
        return _lock_launcher(cfg, model, kernel, dargs, True)

    def launch_d(
        sorted_ids: fx.Int64, sorted_e: fx.Int64, num_valid: fx.Int64, rmeta: fx.Int64, emap: fx.Int64, cuts: fx.Int64,
        M: fx.Int32, nmap: fx.Int32, g: fx.Int32, topk_ids: fx.Int64, mkb: fx.Int64, flags: fx.Int64, stamp: fx.Int32,
        grid: fx.Int32, stream: fx.Stream,
    ):  # fmt: skip
        loc = locals()
        kernel(*[loc[k] for k in dargs]).launch(grid=(fx.Int64(grid), 1, 1), block=(256, 1, 1), stream=stream)

    return flyc.jit(launch_d)


# --------------------------------------------------------------------------------------------- lock-step row pieces
def compile_lock_sort(cfg: ZMoeConfig, model=None, parts=False):
    """ZMoeConfig.lock_on: the scatter kernel of the sorter with the lock rule in it.  It takes the place
    of the last kernel of FlyDSL's sorter (P23: prefix sum of the experts' padded row counts, scatter of the rows of
    expert `block id`, sentinels, the tiles' expert ids), reads what the sorter's count kernels left in the workspace
    (a byte per (expert, token): route slot + 1; the experts' row counts) and writes the same four outputs.
    One workgroup per expert, a lane per expert.  Every workgroup evaluates the rule from the row counts (kernel/cut.py:
    lock_expert, lock_target, lock_k, lock_hot_cost, lock_pick; the same expressions as the host mirror lock_rule):
      1. per expert: its tiles in the default plan and their cost; sums, the costliest tile, tiles in front (wscan: a
         DPP scan per wavefront, the four wavefronts' totals through LDS);
      2. per target (six, side by side): pieces of every expert, their cost, the cost left on the cold line; 18 sums;
      3. the target whose balance is nearest to the aim inside the window, or none (64-bit integer fractions on
         wave-uniform values), and none where the default plan takes the count line or the aligned grid;
      4. per expert: its pieces (0: cold), prefix sums of the pieces and of the cold tiles: the line index of its
         first tile (hot pieces first, then the cold tiles, both in expert order).
    Then the workgroup scatters the rows of ITS expert: row r of a hot expert goes to (piece, row inside the piece)
    by one division (lock_piece), a cold expert's rows as the sorter lays them; with every row it writes the route's
    entry of the route -> row table, and for its tiles the expert's global id (both are the plan tail's work in a
    build without lock_on: its lock variant only makes the cut table).  With no hot expert the sorted rows and
    weights are those of FlyDSL's sorter, word for word.  Workgroup 0 writes the row count and, behind it, the rule's
    result for the plan tail (kernel/cut.py LOCK_W).  Arithmetic and prefix sums only: no search, no table, nothing
    from the host but the grid.  -> (kernel, argument names)."""
    K, BM, nm, U, E = cfg.K, cfg.BM, cfg.nm, cfg.U, cfg.E
    assert cfg.LOCK
    model = model or ZC.model(cfg.H, cfg.bpe, nm)
    CBT = ZC.lock_cb(U, nm, model)
    assert all(CBT[n + 1] > CBT[n] for n in range(1, nm)), "the lock rule interpolates a rising cost line"
    FLAT = int(model.flat)
    WIN = tuple(int(x) for x in ZC.lock_window(model))  # the balance window and its aim (kernel/cut.py; a cost model may carry its own)
    NJ = len(ZC.LOCK_J)
    NQ = (3 * NJ + 3) // 4
    # LDS: a 16 B record per lane (= expert), then the four wavefronts' totals of a scan (16 NQ bytes each)
    REC, WS = 0, 4096
    LS = fx.struct(type("LockShared", (), {"__annotations__": {"buf": fx.Array[fx.Int8, WS + 4 * 16 * NQ, 16]}}))
    sel = lambda c, a, b: c.select(a, b)  # noqa: E731
    WSK = tuple(cfg.wskew) if cfg.wskew and "L" in cfg.wskew[2] else ()  # debug build: wavefront skew behind every barrier here
    NOBAR = "lnobar" in cfg.xdbg  # debug build (tests of the skew scan): the record of my expert is read WITHOUT the barrier behind its store

    @flyc.jit
    def _skew(tid):
        ts0 = now()
        while (((i32(WSK[0] if WSK else 0) >> uni(tid // i32(64))) & i32(1)) != i32(0)) & ((now() - ts0) < fx.Int64((WSK[1] if WSK else 0) * (TICKS_PER_S // 1_000_000))):
            rocdl.s_sleep(1)

    def bar(tid):
        gpu.barrier()
        if WSK:
            _skew(tid)

    def wscan(L, tid, scans=(), sums=(), maxs=()):
        """Per-lane values (>= 0) over the 256 lanes of the workgroup -> (per value of `scans`: the sum over the lanes
        in front of mine; wave-uniform: the totals of `scans` then of `sums`; the maxima of `maxs`).  Every wavefront
        scans / folds its own 64 lanes (DPP: flydsl coop) and stores its totals to its own cells (all its lanes store
        the same words to the same address); behind ONE barrier every lane reads the four wavefronts' cells: the
        totals of the wavefronts in front of mine complete my prefix.  A second barrier behind the reads: the cells
        are written again by the next scan."""
        wv = tid // i32(64)
        ex, tot = [], []
        for v in scans:
            _, e_, a_ = fx.coop.warp_scan_with_aggregate(v, fx.ReductionOp.ADD, width=64)
            ex.append(i32(e_))
            tot.append(i32(a_))
        tot = tot + [i32(fx.coop.warp_reduce(v, fx.ReductionOp.ADD, width=64)) for v in sums]
        mx = [i32(fx.coop.warp_reduce(v, fx.ReductionOp.MAX, width=64)) for v in maxs]
        cells = tot + mx
        nq = (len(cells) + 3) // 4
        assert nq <= NQ
        cells = cells + [i32(0)] * (4 * nq - len(cells))
        for q in range(nq):
            lds_st(L + wv * i32(16 * nq), WS + 16 * q, fx.Vector.from_elements(cells[4 * q : 4 * q + 4], fx.Int32), 16)
        wait_lgkm0()
        bar(tid)
        pre, all_, amx = list(ex), [i32(0)] * len(tot), [i32(0)] * len(mx)
        for w in range(4):
            vec = [fx.Vector(lds_ld(L, WS + w * 16 * nq + 16 * q, v4i(), 16)) for q in range(nq)]
            for i in range(len(tot)):
                x = i32(vec[i // 4][i % 4])
                all_[i] = all_[i] + x
                if i < len(ex):
                    pre[i] = pre[i] + (wv > i32(w)).select(x, i32(0))
            for i in range(len(mx)):
                amx[i] = fx.max(amx[i], i32(vec[(len(tot) + i) // 4][(len(tot) + i) % 4]))
        wait_lgkm0()  # my reads are done before the cells are written again
        bar(tid)
        return pre, [uni(x) for x in all_], [uni(x) for x in amx]

    @flyc.jit
    def rule_c(L, tid, cnt, g, lock):
        """The rule from the experts' rows (lane = expert; a lane without an enabled expert: 0) -> per lane: rows, line
        index of its first tile, pieces (0: cold); wave-uniform: hot ranks, tiles of the line, and the words for the
        plan tail (kernel/cut.py LOCK_W).  (Also what the one-launch plan of a lock_on build runs: `parts`.)"""
        nb, tl, cost, cmx = ZC.lock_expert(cnt, CBT, nm, sel, i32)
        pre1, all1, mx1 = wscan(L, tid, [tl], [cost], [cmx])  # tiles of the default plan in front of mine
        nt0, C0, cmax0 = all1[0], all1[1], mx1[0]
        flat0 = ZC.flat_rule(nt0, i32(U), g, C0, cmax0, FLAT, fx.max, fx.min, i32)
        near0 = ZC.near_equal(nt0, C0, cmax0, FLAT, i32)
        keep = flat0 | (near0 & (nt0 <= g))  # the default plan does not cut by work: the count line, the aligned grid
        tg = [ZC.lock_target(C0, j, g, CBT, nm, sel, i32) for j in ZC.LOCK_J]  # (ok, Hn, Hd) of the six targets: wave-uniform
        anyok = tg[0][0]
        for t_ in tg[1:]:
            anyok = anyok | t_[0]
        go = anyok & (lock != i32(0)) & (keep.select(i32(1), i32(0)) == i32(0))
        # the default plan unless a target is taken: no pieces, the sorter's tiles in expert order
        sj, kf, hc, cc = i32(-1), i32(0), i32(0), i32(0)
        kh, ntl, base = i32(0), nt0, pre1[0]
        if go:  # (wave-uniform: no target in range, or the default plan is kept: none of this runs)
            ks, vals = [], []
            for ok, Hn, Hd in tg:
                kj = ZC.lock_k(cnt, tl, ok, Hn, Hd, sel, fx.max, i32)
                ks.append(kj)
                vals += [kj, ZC.lock_hot_cost(nb, kj, CBT, nm, sel, fx.max, i32), (kj == i32(0)).select(cost, i32(0))]
            tot = wscan(L, tid, (), vals)[1]
            sj = uni(ZC.lock_pick([(tg[i][0], tot[3 * i], tot[3 * i + 1], tot[3 * i + 2]) for i in range(NJ)], g, sel, i32, fx.Int64, WIN))
            for i in range_constexpr(NJ):
                kf = (sj == i32(i)).select(ks[i], kf)
                hc = (sj == i32(i)).select(tot[3 * i + 1], hc)
                cc = (sj == i32(i)).select(tot[3 * i + 2], cc)
            pre2, all2, _ = wscan(L, tid, [kf, (kf == i32(0)).select(tl, i32(0))])  # pieces and cold tiles in front of mine
            kh = all2[0]
            ntl = kh + all2[1]
            base = (kf > i32(0)).select(pre2[0], kh + pre2[1])
        fl = flat0.select(i32(1), i32(0)) | near0.select(i32(2), i32(0)) | keep.select(i32(4), i32(0))
        return cnt, base, kf, uni(kh), uni(ntl), uni(sj) + i32(1), C0, nt0, cmax0, uni(fl), uni(hc), uni(cc)

    def go_of(nt0, C0, cmax0, g):
        """The rule's first decision from the sums of the default plan's line (the expressions of rule_c with the rule
        switched on) -> (go: a target is in range and the default plan cuts by work; the flag word of LOCK_W).  Not go:
        the rule keeps the default plan whatever the experts' rows are (the one-launch plan then takes the path of the
        build without lock_on: compile_plan_tail p1_lock)."""
        flat0 = ZC.flat_rule(nt0, i32(U), g, C0, cmax0, FLAT, fx.max, fx.min, i32)
        near0 = ZC.near_equal(nt0, C0, cmax0, FLAT, i32)
        keep = flat0 | (near0 & (nt0 <= g))
        anyok = None
        for j in ZC.LOCK_J:
            ok = ZC.lock_target(C0, j, g, CBT, nm, sel, i32)[0]
            anyok = ok if anyok is None else anyok | ok
        go = anyok & (keep.select(i32(1), i32(0)) == i32(0))
        return go, uni(flat0.select(i32(1), i32(0)) | near0.select(i32(2), i32(0)) | keep.select(i32(4), i32(0)))

    if parts:  # plan_one AND lock_on: compile_plan_tail(one=True) runs the rule inside zmoe_plan1 (its LDS has this layout in front)
        return types.SimpleNamespace(rule_c=rule_c, wscan=wscan, bar=bar, go_of=go_of, CBT=CBT, REC=REC, WS=WS, END=WS + 4 * 16 * NQ)

    @flyc.jit
    def rule(L, tid, rws, mask, msize, M, g, nmask, lock):
        """The experts' rows from the sorter's workspace (an expert the mask disables: 0), then rule_c."""
        ine = tid < i32(E)
        cnt = i32(bld(rws, ine.select((msize + tid) * i32(4), i32(OOB)), T.i32))
        mv = i32(bld(rsrc(mask, nmask * i32(4)), ine.select(tid * i32(4), i32(OOB)), T.i32))
        en = ine & ((nmask == i32(0)) | (mv != i32(0)))
        cnt = en.select(fx.max(i32(0), fx.min(cnt, M)), i32(0))  # (an expert has at most one row per token)
        cnt, base, kf, kh, ntl, sj1, C0, nt0, cmax0, fl, hc, cc = rule_c(L, tid, cnt, g, lock)
        return cnt, base, kf, kh, ntl, sj1, C0, nt0, cmax0, fl, hc, cc

    def mesh_word(tid, it, mbase, wpr, M, rws):
        """Mesh words [256 it, +256) of my expert's row: lane tid has word w = 256 it + tid, the tokens 4 w .. 4 w + 3
        (a byte each: route slot + 1, 0: the token has no route to the expert) -> (rows in the word, per token: (has a
        row, token, slot))."""
        widx = it * i32(256) + tid
        okw = widx < wpr
        word = i32(bld(rws, okw.select(mbase + widx * i32(4), i32(OOB)), T.i32))
        n, toks = i32(0), []
        for c in range(4):
            x = word.shrui(i32(8 * c)) & i32(0xFF)
            tok = widx * i32(4) + i32(c)
            h = okw & (x != i32(0)) & (tok < M)
            n = n + h.select(i32(1), i32(0))
            toks.append((h, tok, x - i32(1)))
        return n, toks

    def scatter(toks, r, hot, tb, q, m, rtw, rsid, rsw, rrm):
        """The rows of my word, the first one row r of the expert (token order): a hot expert's row goes to (piece, row
        inside the piece), a cold expert's rows lie as the sorter lays them.  Also the route -> row table (what the
        plan tail writes from the sorted rows in a build without lock_on)."""
        for h, tok, slot in toks:
            i, ro = ZC.lock_piece(r, q, m, i32, sel, fx.max)
            p = hot.select((tb + i) * i32(BM) + ro, tb * i32(BM) + r)
            off = h.select(p * i32(4), i32(OOB))
            route = tok * i32(K) + slot
            wv = bld(rtw, h.select(route * i32(4), i32(OOB)), T.i32)
            bst((slot << i32(24)) | tok, rsid, off)
            bst(wv, rsw, off)
            bst(p, rrm, h.select(route * i32(4), i32(OOB)))
            r = r + h.select(i32(1), i32(0))

    def zmoe_lock_sort(
        wsp: fx.Int64, topk_w: fx.Int64, sorted_ids: fx.Int64, sorted_w: fx.Int64, sorted_e: fx.Int64, num_valid: fx.Int64, mask: fx.Int64, rmeta: fx.Int64,
        M: fx.Int32, mstride: fx.Int32, msize: fx.Int32, g: fx.Int32, nmask: fx.Int32, lock: fx.Int32, cap: fx.Int32,
    ):  # fmt: skip
        lds = fx.SharedAllocator().allocate(LS).peek()
        L = fx.Int32(fx.ptrtoint(lds.buf.ptr))
        bid, tid = fx.Int32(gpu.block_id("x")), fx.Int32(gpu.thread_id("x"))
        rws = rsrc(wsp, (msize + i32(E + 1)) * i32(4))
        cnt, base, kf, kh, ntl, sj1, C0, nt0, cmax0, fl, hc, cc = rule(L, tid, rws, mask, msize, M, g, nmask, lock)
        words = [kh, sj1, C0, nt0, cmax0, fl, hc, cc, ntl]
        # my workgroup's expert: the record of lane `block id`
        lds_st(L, i32(REC) + tid * i32(16), fx.Vector.from_elements([cnt, base, kf, i32(0)], fx.Int32), 16)
        wait_lgkm0()
        if const_expr(NOBAR):  # (debug: the faulty kernel the skew test must catch; the skew alone, no barrier)
            if const_expr(bool(WSK)):
                _skew(tid)
        else:
            bar(tid)
        rec = fx.Vector(lds_ld(L + bid * i32(16), REC, v4i(), 16))
        cb_, tb, kb = uni(rec[0]), uni(rec[1]), uni(rec[2])
        wait_lgkm0()
        nbb, tlb, _, _ = ZC.lock_expert(cb_, CBT, nm, sel, i32)
        hot = kb > i32(0)
        q, m = ZC.lock_split(nbb, kb, fx.max, i32)
        rsid, rsw, rse = rsrc(sorted_ids, cap * i32(4)), rsrc(sorted_w, cap * i32(4)), rsrc(sorted_e, (cap // i32(BM) + i32(1)) * i32(4))
        # workgroup 0: the row count (as the sorter: padded rows, tokens) and the rule's result for the plan tail
        z = (bid == i32(0)) & (tid == i32(0))
        rnv = rsrc(num_valid, 64)
        bst(ntl * i32(BM), rnv, z.select(i32(0), i32(OOB)))
        bst(M, rnv, z.select(i32(4), i32(OOB)))
        for w_ in range_constexpr(len(words)):
            bst(words[w_], rnv, z.select(i32((ZC.LOCK_W + w_) * 4), i32(OOB)))
        # the expert of my tiles: its GLOBAL id (FlyDSL's sorter writes the rank among the enabled experts and the
        # plan tail maps it back; here the workgroup is the expert)
        ntb = hot.select(kb, tlb)
        j = i32(0)
        while j < ntb:
            bst(bid, rse, ((j + tid) < ntb).select((tb + j + tid) * i32(4), i32(OOB)))
            j = j + i32(256)
        # my expert's rows, in token order: 256 mesh words (1024 tokens) per round
        wpr = mstride >> i32(2)
        mbase = bid * mstride
        rtw, rrm = rsrc(topk_w, M * i32(K * 4)), rsrc(rmeta, M * i32(K * 4))
        nit = (cb_ > i32(0)).select((wpr + i32(255)) // i32(256), i32(0))
        pos = i32(0)
        it = i32(0)
        while it < nit:
            n, toks = mesh_word(tid, it, mbase, wpr, M, rws)
            pre, tot, _ = wscan(L, tid, [n])  # rows of this round in front of my word, and in the round
            scatter(toks, pos + pre[0], hot, tb, q, m, rtw, rsid, rsw, rrm)
            pos = pos + tot[0]
            it = it + i32(1)
        # padding rows: behind the rows of every piece (hot), behind the rows of the last tile (cold)
        npc = hot.select(kb, (cb_ > i32(0)).select(i32(1), i32(0)))
        i = i32(0)
        while i < npc:
            blk = q + (i < m).select(i32(1), i32(0))
            rows = hot.select((i == kb - i32(1)).select(cb_ - i32(16) * (nbb - blk), i32(16) * blk), cb_ - i32(BM) * (tlb - i32(1)))
            tile = hot.select(tb + i, tb + tlb - i32(1))
            off = ((tid >= rows) & (tid < i32(BM))).select((tile * i32(BM) + tid) * i32(4), i32(OOB))
            bst(i32(K << 24) | M, rsid, off)
            bst(i32(0), rsw, off)
            i = i + i32(1)

    sargs = list(inspect.signature(zmoe_lock_sort).parameters)
    return flyc.kernel(name="zmoe_lock_sort", known_block_size=[256, 1, 1])(zmoe_lock_sort), sargs


_COUNT3 = {}


def _lock_count3(num_experts, topk, unit_size, has_mask):
    """ZMoeConfig.lock_on, calls above 2048 tokens: the three count kernels of the multiphase path of FlyDSL's sorter
    (clear the workspace, scatter the routes into the expert mesh, count every expert's rows) as ONE launcher,
    i.e. one host call, as FlyDSL's fused launcher has them in front of its scatter kernel.  The kernels are
    FlyDSL's, untouched: their launchers are called inside this one."""
    key = (num_experts, topk, unit_size, has_mask)
    if key not in _COUNT3:
        clear_ws, p0, p1, _, _, _, _ = ZS.module()._compile_moe_sorting_multiphase(num_experts=num_experts, topk=topk, unit_size=unit_size, has_mask=has_mask)

        def launch_count3(
            topk_ids: fx.Tensor, workspace: fx.Tensor, expert_mask_tensor: fx.Tensor, i32_tokens: fx.Int32, i32_mesh_stride: fx.Int32, i32_mesh_size: fx.Int32,
            i32_ws_total: fx.Int32, i32_p0_niters: fx.Int32, n_grid_k1: fx.Int32, n_grid_k2: fx.Int32, stream: fx.Stream = fx.Stream(None),
        ):  # fmt: skip
            clear_ws(workspace, i32_ws_total, n_grid_k1, stream=stream)
            p0(topk_ids, workspace, i32_tokens, i32_mesh_stride, i32_p0_niters, n_grid_k2, stream=stream)
            p1(workspace, expert_mask_tensor, i32_mesh_stride, i32_mesh_size, stream=stream)

        _COUNT3[key] = flyc.jit(launch_count3)
    return _COUNT3[key]


def _lock_launcher(cfg, model, pkernel, pargs, dup):
    """One host call: the lock sorter (a workgroup per expert), then the plan tail."""
    skernel, sargs = compile_lock_sort(cfg, model)
    E = cfg.E
    if dup:

        def launch_lock_d(
            wsp: fx.Int64, topk_w: fx.Int64, sorted_ids: fx.Int64, sorted_w: fx.Int64, sorted_e: fx.Int64, num_valid: fx.Int64, mask: fx.Int64,
            M: fx.Int32, mstride: fx.Int32, msize: fx.Int32, g: fx.Int32, nmask: fx.Int32, lock: fx.Int32, cap: fx.Int32,
            rmeta: fx.Int64, emap: fx.Int64, cuts: fx.Int64, nmap: fx.Int32, topk_ids: fx.Int64, mkb: fx.Int64, flags: fx.Int64, stamp: fx.Int32,
            grid: fx.Int32, stream: fx.Stream,
        ):  # fmt: skip
            loc = locals()
            skernel(*[loc[k] for k in sargs]).launch(grid=(E, 1, 1), block=(256, 1, 1), stream=stream)
            pkernel(*[loc[k] for k in pargs]).launch(grid=(fx.Int64(grid), 1, 1), block=(256, 1, 1), stream=stream)

        assert set(sargs + pargs) | {"grid", "stream"} == set(inspect.signature(launch_lock_d).parameters)
        return flyc.jit(launch_lock_d)

    def launch_lock(
        wsp: fx.Int64, topk_w: fx.Int64, sorted_ids: fx.Int64, sorted_w: fx.Int64, sorted_e: fx.Int64, num_valid: fx.Int64, mask: fx.Int64,
        M: fx.Int32, mstride: fx.Int32, msize: fx.Int32, g: fx.Int32, nmask: fx.Int32, lock: fx.Int32, cap: fx.Int32,
        rmeta: fx.Int64, emap: fx.Int64, cuts: fx.Int64, nmap: fx.Int32, grid: fx.Int32, stream: fx.Stream,
    ):  # fmt: skip
        loc = locals()
        skernel(*[loc[k] for k in sargs]).launch(grid=(E, 1, 1), block=(256, 1, 1), stream=stream)
        pkernel(*[loc[k] for k in pargs]).launch(grid=(fx.Int64(grid), 1, 1), block=(256, 1, 1), stream=stream)

    assert set(sargs + pargs) | {"grid", "stream"} == set(inspect.signature(launch_lock).parameters)
    return flyc.jit(launch_lock)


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
