"""This module holds the configuration of a Z-MoE build and the names that the kernels and the host share.

It defines the constants of the layouts (the buffers, the cut table, the LDS scratch of the plans and of the
reducers), TAG_VALUES, the class ZMoeConfig with every switch of a build, and the schedule in closed form (xcd_rank,
unit_range, writers).  It makes no kernel.  compute.py, plan_kernels.py and zmoe.py take these names from here, and
the docstring of zmoe.py describes the design.  The module needs FlyDSL, because kernel/dsl.py and kernel/ktime.py,
which give it the cache policies and a stamp slot, import it.
"""

from __future__ import annotations

from dataclasses import dataclass

from zmoe.kernel import cut as ZC
from zmoe.kernel import ktime
from zmoe.kernel.dsl import AUX_NT, AUX_SC1, AUX_SYS

T_WAIT_END = ktime.T_AUX0  # stamp slot: end of the reducers' flag wait
C = 64  # neurons per unit
LDS_LIMIT = 163840
FLAG_STRIDE = 128  # bytes between done flags (own line each); line 0 = status word, flag of rank r on line 1 + r
# Cache policies (data that crosses XCDs inside a launch takes sc1 stores and sc1 / nt loads: assumption (b) in the
# docstring of zmoe.py)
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


# The four constants below belong to the channel scales of the q15 slab (ZMoeConfig.slab_cs).  cs_tables in zmoe.py
# makes the tables and the fold with them.
CS_WIN = 3  # log2 of the window: after the scaling no row of a slot is more than 2^3 = 8 x above the slot's smallest level
CS_SMAX = 30  # the largest exponent
CS_FLOOR = 32  # no folded E8M0 byte goes below it: the bf16 weights the sweeps make (>= 2^-96) and their sums stay normal numbers
CS_HDR = 64  # bytes in front of the tables; dword 0: bit 1 = the layer has exponents, bit 0 = some expert has factors of its own


SHADOW_S1 = ("st", "rd", "sc", "u2", "lw", "bw", "fl", "sp")  # ZMoeConfig.shadow of the default build
DPU_MARK = 14  # ZMoeConfig.kpass (debug build) with dpu: the slot of a piece record that says the piece took the dpu chain
# zmoe-final, zmoe-r11, zmoe-r13, zmoe-r13b, zmoe-r13c, zmoe-r14 and zmoe-r14b name the seven tagged states of this
# kernel, day 4 to day 8 of the work; the last is this package.  The default build of every state gives the output bits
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
    # so the argument of the docstring of zmoe.py holds unchanged (the last R launch ids reduce).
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
