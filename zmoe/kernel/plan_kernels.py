"""This module holds the plan kernels of Z-MoE.

compile_plan_tail makes the plan tail, the kernel that runs after the sorter and writes the sorted position of every
route and the cut by work.  With one=True it makes zmoe_plan1, which is the sorter and the plan tail in one kernel.
compile_lock_sort makes the sorter of lock-step row pieces (ZMoeConfig.lock_on), and _lock_launcher puts that sorter
and a plan tail into one host call.  The docstring of zmoe.py describes the design, and docs/02-the-idea.md explains
the cut and the plans.
"""

from __future__ import annotations

import inspect
import types

import flydsl.compiler as flyc
import flydsl.expr as fx
from flydsl.expr import Int32 as i32
from flydsl.expr import gpu, range_constexpr, rocdl
from flydsl.expr.primitive import const_expr
from flydsl.expr.typing import T

from zmoe.kernel import cut as ZC
from zmoe.kernel import sorter as ZS
from zmoe.kernel.config import (
    AUXF, CUT_HDR, FLAG_STRIDE, P1_DUMP, P1_LDS, P1_MESH, P1_S1, P1_S1B, P1_S2, P1_STRIDE, P1_TN, P1_X, TW_SH,
    ZMoeConfig, cut_tw, fit_low_model, mask_words,
)  # fmt: skip
from zmoe.kernel.dsl import OOB, TICKS_PER_S, bld, bst, lds_ld, lds_st, now, rsrc, uni, v4i, wait_lgkm0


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
