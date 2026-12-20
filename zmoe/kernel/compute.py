"""This module holds the compute kernel of Z-MoE.

compile_zmoe makes the kernel `zmoe` of one configuration and returns its launcher.  The kernel holds the direct
plans, the sweeps (make_sweep), what a workgroup does with a piece (make_phases, piece) and the reducers (make_tail).
The helpers in front of compile_zmoe pack two fp32 quads into a slot of a half-size slab and widen them again
(_pack_half, _widen2).  The docstring of zmoe.py describes the design, and docs/03-the-kernel.md explains the passes,
the slabs, the flags and the reduction.
"""

from __future__ import annotations

import inspect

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
from zmoe.kernel.config import (
    AUXF, AUXR, AUXS, AUXW, BIG, C, CS_HDR, CUT_HDR, CUT_OFF, DPU_MARK, EARLY_OFF, FLAG_STRIDE, FR_CACHE, FR_ENT,
    FR_PCA, FR_PCB, PACK_BYTES, PLAN_BYTES, PLAN_SLOT, PL_RP, PL_SR, PL_TE, SC_BT, SC_C, SC_C2, SC_DUMP, SC_RP, SC_S1,
    SC_S2, SC_SR, SC_X, TW_SH, T_WAIT_END, ZMoeConfig, _LAX, cut_tw, kb_gate, mask_words, unit_range, xcd_rank,
)  # fmt: skip
from zmoe.kernel.dsl import (
    AUX_SC1, OOB, TICKS_PER_S, bld, bst, dma, dpp, lds_ld, lds_st, now, pack_bf16x2, raw, rsrc, uni, v4f, v4i,
    wait_lgkm0, xcc_id,
)  # fmt: skip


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
        live = (bid < ge) & (bad == i32(0))  # workers = the first ge launch ids (assumed to start first: the docstring of zmoe.py), spread evenly over the XCDs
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
