"""A float planner for lock-step row pieces, kept as an independent reference.

test_lock_rule.py compares the integer rule of the kernel (zmoe/kernel/cut.py lock_table) with make_plan here.  The
test takes the functions and the two constants from this source by name, so nothing is imported from this file.
"""
import numpy as np

from zmoe.kernel import cut as ZC


def split_rows(n, kind, h, s_fix, share, a, b, eq):
    """Rows of one expert -> row counts of its pieces."""
    if kind == "L":
        s = -(-n // h)
        if not eq:
            return [min(h, n - i * h) for i in range(s)]
    elif kind == "S":
        s = max(1, min(s_fix, n))
    else:  # "A": by the expert's cost against the mean share; pieces of at least h rows (one piece if fewer), at most 128
        c = a + b * -(-n // 16)
        s = max(1, int(c / share + 0.5))
        s = max(-(-n // 128), min(s, max(1, n // h)))
    return [n // s + (1 if i < n % s else 0) for i in range(s)]


def lists_plan(cnt, o, g=256, xcds=8):
    """Whole tiles only (kinds L, A, S).  cnt: rows per expert -> (per rank [(expert, piece index, rows)], stats)."""
    kind, h, s_fix, eq = o["kind"], int(o.get("h", 32)), int(o.get("s", 8)), "eq" in o
    a, b, lam = float(o.get("a", 780)), float(o.get("b", 200)), float(o.get("lam", 600)) / 1000
    act = [(int(e), int(n)) for e, n in enumerate(cnt) if n > 0]
    tot = sum(a + b * -(-n // 16) for _, n in act)
    share = tot / g
    groups = [(e, split_rows(n, kind, h, s_fix, share, a, b, eq)) for e, n in act]
    ntl = sum(len(p) for _, p in groups)
    ge = min(g, ntl)
    nx = [ge // xcds + (1 if x < ge % xcds else 0) for x in range(xcds)]
    r0 = np.concatenate([[0], np.cumsum(nx)])
    load = np.zeros(ge)
    lists = [[] for _ in range(ge)]
    cost = lambda rows, first: (a if first else a * lam) + b * -(-rows // 16)  # noqa: E731
    hot = sorted([q for q in groups if len(q[1]) > 1], key=lambda q: -len(q[1]))
    cold = sorted([q for q in groups if len(q[1]) == 1], key=lambda q: -q[1][0])
    locked = 0
    for e, pieces in hot:
        i = 0
        while i < len(pieces):  # chunks of at most one XCD's ranks
            x = int(np.argmin([load[r0[k] : r0[k + 1]].sum() if nx[k] else 1e30 for k in range(xcds)]))
            ch = pieces[i : i + nx[x]]
            rk = r0[x] + np.argsort(load[r0[x] : r0[x + 1]], kind="stable")[: len(ch)]
            rk = sorted(int(r) for r in rk)
            locked += len(ch) - 1 if np.ptp(load[rk]) < 1e-6 else 0
            for j, (r, rows) in enumerate(zip(rk, ch)):
                lists[r].append((e, i + j, rows))
                load[r] += cost(rows, j == 0 and i == 0)
            i += len(ch)
    for e, pieces in cold:
        r = int(np.argmin(load))
        lists[r].append((e, 0, pieces[0]))
        load[r] += cost(pieces[0], True)
    if "x" in o:  # the same lists, dealt over the XCDs
        tgt = sorted(range(ge), key=lambda q: (q - r0[np.searchsorted(r0, q, side="right") - 1], q))
        nl = [None] * ge
        for r in range(ge):
            nl[tgt[r]] = lists[r]
        lists = nl
        load = np.array([sum(cost(t[2], t[1] == 0) for t in l) for l in lists])
    return lists, dict(pieces_hot=sum(len(p) for _, p in hot), hot=len(hot), hot_ranks=0, locked0=locked, load_max=float(load.max() / load.mean()),
                       load_min=float(load.min() / load.mean()))  # fmt: skip


def hybrid_plan(cnt, o, U, nm, g=256, xcds=8):
    """Kind K: hot experts are cut BY ROWS into k whole pieces of about `rr` rows, one hot rank each (ranks 0 .. Kh - 1,
    the pieces of an expert on consecutive ranks, every hot rank starts its piece at t = 0); everything else (cold
    experts, the remainders of hot ones) is the cold line in expert order, cut BY WORK over the other ranks with the
    production rule (kernel/cut.py cut_table, the host mirror of the plan kernel): K seams there, as today.
    Kind C: no hot ranks at all: the production tile list with the host mirror's cut (options sf / ss: snap_f / snap_s)."""
    m = o["model"]
    bmx = 16 * nm
    kmax = int(o.get("kmax", 1 << 20))
    act = [(int(e), int(n)) for e, n in enumerate(cnt) if n > 0]
    rule = o["kind"] == "R"
    blk = rule or "blk" in o
    # the mean share of the production cost line (the sorter's tiles: nm blocks each, the expert's last one shorter)
    cb = [0] + [ZC.cost_blocks(n, U, m) for n in range(1, nm + 1)]
    C0 = sum((-(-n // 16) // nm) * cb[nm] + cb[-(-n // 16) % nm] for _, n in act)
    tgt = C0 / g * float(o.get("kap", 1000)) / 1000
    lock_ok = cb[1] <= tgt <= cb[nm]
    if tgt >= cb[nm]:
        hbf = nm * tgt / cb[nm]
    elif tgt < cb[1]:
        hbf = tgt / cb[1]
    else:
        n = max(n for n in range(1, nm) if cb[n] <= tgt)
        hbf = n + (tgt - cb[n]) / (cb[n + 1] - cb[n])
    rr = 16 * hbf if rule or o.get("rr") == "auto" else float(o.get("rr", 96))
    tol = float(o.get("tol", 10000 if rule else 120)) / 1000
    hot, cold_t = [], []  # hot: (e, [per rank: [rows of its tiles]]); cold tiles (e, piece index, rows)
    for e, n in act:
        q = n / rr
        k = int(q + 0.5)
        rem = 0
        if o["kind"] == "C" or (rule and not lock_ok) or k < 2 and int(q) < 2:
            k = 0
        elif k >= 2 and abs(q / k - 1) <= tol:
            if rule:
                k = max(k, -(-(-(-n // 16)) // nm))  # a piece is one tile: at most nm blocks
        else:
            k = int(q)
            k = k if k >= 2 else 0
            rem = n - int(k * rr) if k else 0
        if k > kmax:  # at most kmax row pieces: the rest of the expert stays on the cold line
            k = kmax
            rem = n - int(k * rr)
        pid = 0
        if k:
            body = n - rem
            per = []
            nb = -(-body // 16)
            done = 0
            for i in range(k):
                if "rag" in o:  # ragged: pieces of rr rows, the last one what is left (unequal row blocks inside a group)
                    rows = min(int(rr), body - done) if i < k - 1 else body - done
                elif blk:  # whole 16-row blocks (the last piece holds the expert's short block)
                    rows = min(16 * (nb // k + (1 if i < nb % k else 0)), body - done)
                else:
                    rows = body // k + (1 if i < body % k else 0)
                done += rows
                mt = -(-rows // bmx)
                per.append([(e, pid + j, rows // mt + (1 if j < rows % mt else 0)) for j in range(mt)])
                pid += mt
            assert done == body
            hot.append((e, per))
        else:
            rem = n
        while rem > 0:
            cold_t.append((e, pid, min(bmx, rem)))
            pid += 1
            rem -= min(bmx, rem)
    if rule and sum(len(per) for _, per in hot) >= g and cold_t:  # no rank left for the cold line: the production plan
        hot, cold_t = [], [(e, j, min(bmx, n - j * bmx)) for e, n in act for j in range(-(-n // bmx))]
    if not (rule or "eo" in o):
        hot.sort(key=lambda q: -len(q[1]))
    Kh = sum(len(per) for _, per in hot)
    # groups in rank order: first-fit decreasing into the XCD blocks so that a group does not straddle two XCDs
    # (rule R and option eo: expert order, as prefix sums on the device give it)
    gx = g // xcds
    bins = [[] for _ in range(xcds + 1)]
    room = [gx] * xcds + [1 << 30]
    for e, per in hot:
        x = xcds if rule or "eo" in o else next(k for k in range(xcds + 1) if room[k] >= len(per))
        bins[x].append(per)
        room[x] -= len(per)
    order = [per for bn in bins for per in bn]
    straddle = sum(1 for x in range(xcds) if bins[x] and room[x] and any(bins[k] for k in range(x + 1, xcds + 1)))
    if "sf" in o or "ss" in o:
        m = m.but(snap_f=int(o.get("sf", m.snap_f)), snap_s=int(o.get("ss", m.snap_s)))
    line, cut, tw = [], [], []
    for per in order:
        for tiles in per:
            cut.append(len(line) * U)
            for t in tiles:
                tw.append((len(cut) - 1, 1))
                line.append(t)
    gc = g - Kh
    assert gc >= 1 or not cold_t
    nt0 = len(line)
    if cold_t:
        nme = [-(-t[2] // 16) for t in cold_t]
        gec, cc, twc = ZC.cut_table(nme, U, gc, m)
        ZC.check_table(nme, U, gec, cc, twc)
        cut += [nt0 * U + c for c in cc[:gec]]
        tw += [(Kh + wf, nw) for wf, nw in twc]
        line += cold_t
        seams = sum(1 for c in cc[1:gec] if c % U)
    else:
        seams = 0
    ge = len(cut)
    cut.append(len(line) * U)
    # model view of the balance: mean cost of a hot rank against the cold line's share (cost blocks of the production model)
    sh = sum(cb[-(-t[2] // 16)] for per in order for tiles in per for t in tiles) / max(Kh, 1)
    sc = sum(cb[-(-t[2] // 16)] for t in cold_t) / max(g - Kh, 1)
    rho = sc / sh if Kh else 0.0
    return line, ge, cut, tw, dict(rho=rho, pieces_hot=sum(len(t) for per in order for t in per), hot=len(hot), hot_ranks=Kh, straddle=straddle, k_seams=seams,
                                   cold_tiles=len(cold_t), ranks_cold=ge - Kh, rr=rr, hbf=hbf, share_tiles=tgt / cb[nm])  # fmt: skip


KAPS = (950, 1000, 1050, 1100, 1150, 1200)  # rule R: the candidate targets, in 1 / 1000 of the mean share of the production cost line


RHO = (800, 920, 1060)  # ... and the window / the aim of rho = cold share / mean hot rank (model cost), in 1 / 1000


def make_plan(cnt, o, U=32, nm=8, g=256):
    """-> (line: tiles (expert, piece index, rows) in line order; ge; cut[0 .. ge] in units; tw[tile] = (first writer, writers); stats).
    Rule R (the closed form a plan kernel could evaluate: a fixed number of prefix-sum passes, no search): per candidate
    target (KAPS) the hot ranks, their model cost and the cold line's share; the candidate whose rho is nearest to
    RHO[1] inside [RHO[0], RHO[2]] is taken; none: the production plan (no hot rank)."""
    if o["kind"] == "R" and "kap" not in o:
        lo, aim, hi = (int(v) for v in o["rho"].split("-")) if "rho" in o else RHO
        best = None
        for kap in KAPS:
            r = hybrid_plan(cnt, dict(o, kap=kap, model=ZC.model(0, 0, nm)), U, nm, g)
            rho = 1000 * r[4]["rho"]
            if r[4]["hot_ranks"] and lo <= rho <= hi and (best is None or abs(rho - aim) < abs(1000 * best[4]["rho"] - aim)):
                best = r
                best[4]["kap"] = kap
        if best is None:
            best = hybrid_plan(cnt, dict(o, kind="C", model=ZC.model(0, 0, nm)), U, nm, g)
            best[4]["kap"] = 0
        line, ge, cut, tw, st = best
        lists = None
    elif o["kind"] in "KCR":
        line, ge, cut, tw, st = hybrid_plan(cnt, dict(o, model=ZC.model(0, 0, nm)), U, nm, g)
        lists = None
    else:
        lists, st = lists_plan(cnt, o, g)
        line, cut, tw = [], [], []
        for r, l in enumerate(lists):
            cut.append(len(line) * U)
            for t in l:
                tw.append((r, 1))
                line.append(t)
        ge = len(lists)
        cut.append(len(line) * U)
    st.update(tiles=len(line), ge=ge, hmax=max(t[2] for t in line), uniq=int((np.asarray(cnt) > 0).sum()))
    return line, ge, cut, tw, st, lists
