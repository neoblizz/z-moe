"""This module defines the cut of Z-MoE by work in pure integer arithmetic.

The arithmetic is shared by the plan kernel (kernel/plan_kernels.py emits the same expressions on DSL values) and the
host mirror below, which the tests compare with the device.  The module does not import flydsl.

The cost line is defined as follows.  A piece (u units of a tile with n real 16-row blocks) costs F(n) + u v(n), where
F is the fixed part of a piece (its slab stores, the prologues of its down passes, the restart of its gate / up passes)
and v is one unit.  Both come from a CostModel (see model()).  A whole tile is c(n) = F(n) + U v(n), expressed in
integer cost blocks (a tile of one row block = QB blocks).  P is the prefix sum of c over the tiles in sorter order,
and C = P[tiles].

The cut rule is a closed form per rank w with one inequality, where ge is the number of ranks that get work
(workers(), at most g):
    x_w = w C / ge                                 ideal cut on the cost line
    tile t = the tile with P[t] <= x_w < P[t+1],   d = x_w - P[t]
    d < SNAP(n_t)           -> cut at the start of tile t          (whole tiles on both sides)
    c_t - d <= SNAP(n_t)    -> cut at the end of tile t
    else                    -> cut inside the tile at unit floor(d U / c_t)   (a seam: one more piece)
Here SNAP(n) = snap_f F(n) + snap_s C / ge (in 1 / 1024, from the model).  A cut inside a tile costs one more piece
(F(n), plus one more writer for the reducers and more slab traffic for everybody, which grow with the share), whereas
moving the cut to the boundary moves at most SNAP of work to the neighbor.  Each cut is snapped on its own from its
ideal position, so the error of a share is bounded by 2 SNAP and never accumulates.  SNAP is capped at a third of the
share, so that no rank is emptied by two snaps.  Tiles that all cost the same are not snapped.  The cut is then exactly
the equal-unit cut w T // ge, which is the one the direct plan of the compute kernel uses, so both plans give the same
bits.

All positions are kept as integers in units of 1 / ge cost block: x_w -> w C, P[t] -> P[t] ge.  The plan kernel
evaluates the rule per TILE.  For tile t it takes the ranks that have their ideal cut inside the tile,
w in [ceil(P[t] ge / C), ceil(P[t+1] ge / C)), and scatters cut[w].  That is the inverse of the prefix sum without a
table and without a search.
"""

QB = 32  # cost blocks of a whole tile with one real 16-row block


class CostModel:
    """What the cut needs to know about cost.  f(n) is the fixed part of a piece of a tile with n real 16-row
    blocks and v(n) is one unit of it, on any common scale because only ratios enter.  There are two thresholds
    in 1 / 1024.  snap_f (of f(n)) + snap_s (of the share C / ge) is how far a cut is moved to avoid a seam,
    and flat is how much costlier than the mean the costliest tile may be for whole-tile shares (count line,
    aligned grid rule)."""

    def __init__(self, f, v, snap_f=1536, snap_s=0, flat=1434, name="", lock=None):
        self.f, self.v, self.snap_f, self.snap_s, self.flat, self.name = f, v, snap_f, snap_s, flat, name
        # lock-step row pieces (ZMoeConfig.lock_on): (lo, aim, hi) of the balance rho in 1 / 50; None: LOCK_LO, LOCK_AIM,
        # LOCK_HI below.  Like v it belongs to the kernel build: model() sets LOCK_WIN8 for BM 128 and up.
        self.lock = lock

    def but(self, **kw):
        d = dict(f=self.f, v=self.v, snap_f=self.snap_f, snap_s=self.snap_s, flat=self.flat, name=self.name, lock=self.lock)
        d.update(kw)
        return CostModel(**d)


def model(H, bpe, nm):  # noqa: ARG001
    """The production model, fitted on DeepSeek-V3 with MXFP4 weights on the MI355X.
    F is 10 + 30 n microseconds.  v is 28 + 0.5 n^2 microseconds per unit in builds up to BM 64 and
    17.5 + 3.5 n + 0.25 n^2 at BM 128 and up (the per-unit cost belongs to the kernel build).  Only ratios enter, and
    both F and v scale with H, so H and the bytes per weight element are not used.  The fitted values are the seven
    coefficients, the snap distance 1.5 F and the count-line threshold 1.4.  The model was measured on the first
    system against a model made only of quantities of the problem (model_physical).  On DeepSeek-V3 it is 2.2 to
    3.5 % better (2.6 to 3.2 % in a second measurement, on other trace windows).  On the DeepSeek-V3 TP8 shard
    (I = 256) the mean difference is within +-2.5 % with either sign, but single points move 16 to 27 % either way.
    The mean difference was -0.8 / -2.5 % in the first measurement and +1.1 / +0.1 % in the second.  On
    Qwen3-30B-A3B the difference is +-1 %.  Halving or doubling one constant moves the mean by 6 % at most and
    single points by more."""
    v = (lambda n: 112 + 2 * n * n) if nm < 8 else (lambda n: 70 + 14 * n + n * n)
    # lock: the balance window of the lock-step rule (lock_on only; nothing else reads it): LOCK_LO .. LOCK_HI below
    # BM 128, aim 1.00 from BM 128 on (LOCK_WIN8; the comment above LOCK_J has the reason)
    return CostModel(lambda n: 40 + 120 * n, v, name="fit37", lock=None if nm < 8 else LOCK_WIN8)


def model_fit37(nm):
    return model(0, 0, nm)


def model_physical(H, bpe):
    """A model from quantities of the problem and one constant only.  It is NOT used in production.  Per unit of 64
    neurons the kernel streams 192 H weights (64 gate and 64 up rows of H, 64 columns of the H down rows) of bpe bytes
    each (MXFP4: 1/2 + 1/32; bf16: 2) and does 192 H multiply-adds per real row, 16 n rows.  A piece stores 16 n rows
    of H fp32 partials to its slab, which a reducer loads again:
        v(n) = 192 H (bpe + 16 n MA)          f(n) = 2 x 64 n H   (bytes)
    MA is the model's constant, the bytes it charges for one multiply-add (`ma` below is 16 MA)."""
    ma = 0.11651282051282051
    return CostModel(lambda n: 128.0 * n * H, lambda n: 192.0 * H * (bpe + ma * n), name="physical")


def cost_blocks(n, U, m):
    """Whole tile with n real row blocks, in cost blocks (a tile of one block: QB)."""
    one = m.f(1) + U * m.v(1)
    return max(1, int((2 * QB * (m.f(n) + U * m.v(n)) + one) // (2 * one)))


def snap_k(n, U, m):
    """snap_f / 1024 of f(n), in 1 / 1024 cost block."""
    return int((m.snap_f * QB * m.f(n)) // (m.f(1) + U * m.v(1)))


def workers(g, C, cmax, U, mx=max, mn=min, k=int):
    """The number of ranks that get work.  The share C / ge is then at least one unit of the most expensive
    tile, so two neighboring cuts inside one tile are at least one unit apart.  With equal tiles the result is
    min(g, units).  (mx, mn, k, and sel in the functions below: the DSL's max / min / constant / select when
    traced for the device.)"""
    return mx(k(1), mn(g, (C * U) // mx(cmax, k(1))))


def snap_dist(C, ge, snk, snap_s, mn=min, k=int):
    """SNAP in units of 1 / ge cost block."""
    return mn((snk * ge) // k(1024) + (C * k(snap_s)) // k(1024), C // k(3))


def cut_in_tile(D, c, ge, U, th, sel=lambda c, a, b: a if c else b, k=int):
    """Offset D (1 / ge blocks, 0 <= D < c ge) of an ideal cut inside a tile of cost c -> the unit [0, U] it is cut at."""
    return sel(D < th, k(0), sel(c * ge - D <= th, U, (D * U) // (c * ge)))


def flat_rule(nt, U, g, C, cmax, flat, mx=max, mn=min, k=int):
    """The count line (every tile the same length) hands out whole tiles with no seam when the tiles are a multiple
    of the ranks.  It is kept while the costliest tile is within flat / 1024 of the mean tile, because cutting by
    work there puts a seam into nearly every rank, which costs every share about 7 % (slab traffic), F and a reducer
    round.  At one tile per rank we measured +9 %."""
    gf = mx(k(1), mn(g, nt * U))
    return (nt % gf == k(0)) & near_equal(nt, C, cmax, flat, k)


def near_equal(nt, C, cmax, flat, k=int):
    """The costliest tile is within flat / 1024 of the mean tile.  Only then may the grid rule (fewer workgroups, each
    an equal slice of ONE tile, see docs/02-the-idea.md) replace the cut by work, because with unequal tiles it
    leaves the heavy ones to single workgroups.  With M 1024 real prefill routing at BM 128 we measured 2018
    microseconds with the grid rule against 1409 with the cut by work."""
    return nt * cmax * k(1024) <= C * k(flat)


def tiles_near_equal(nme, U, m):
    c = [cost_blocks(n, U, m) for n in nme]
    return near_equal(len(c), sum(c), max(c, default=0), m.flat)


def fits32(n_tiles, U, g, cmax):
    """The table arithmetic stays below 2^31 (positions are kept in 1 / ge cost blocks)."""
    C = n_tiles * cmax
    return max(C * g, cmax * g * U, C * U, C * 2048) < 2**31


def cdiv(a, b, k=int):
    return (a + b - k(1)) // b


def cut_table(nme, U, g, m):
    """Host mirror of the plan kernel.  nme[t] = real 16-row blocks of tile t (sorter order), m the cost model.
    -> (ge, cut[0..ge] in units, tw[t] = (first writer, writers))."""
    nt = len(nme)
    c = [cost_blocks(n, U, m) for n in nme]
    P = [0]
    for x in c:
        P.append(P[-1] + x)
    C = P[-1]
    if nt == 0:
        return 1, [0, 0], []
    if flat_rule(nt, U, g, C, max(c), m.flat):  # every rank whole tiles, the same number: no seam at all
        c = [1] * nt
        P, C = list(range(nt + 1)), nt
    ge = workers(g, C, max(c), U)
    assert fits32(nt, U, g, max(c))
    equal = nt * max(c) == C  # tiles of one cost: the equal-unit cut w T // ge, nothing snapped
    cut, tw = [None] * (ge + 1), []
    cut[ge] = nt * U
    for t in range(nt):
        th = 0 if equal else snap_dist(C, ge, snap_k(nme[t], U, m), m.snap_s)
        lo, hi = cdiv(P[t] * ge, C), cdiv(P[t + 1] * ge, C)
        a_lo = a_hi = -1
        for w in range(lo, hi):
            a = cut_in_tile(w * C - P[t] * ge, c[t], ge, U, th)
            cut[w] = t * U + a
            a_lo = a if w == lo else a_lo
            a_hi = a
        wf = lo if a_lo == 0 else lo - 1
        wl = hi - 2 if a_hi == U else hi - 1
        tw.append((wf, wl - wf + 1))
    return ge, cut, tw


def check_table(nme, U, ge, cut, tw):
    """Checks the properties the kernel relies on.  The cuts are monotone and cover every unit once, and tile t is
    written by exactly the ranks tw[t] = (wf, nw), each of them with at least one unit of it (the reducer reads slab
    tile + w for all)."""
    nt = len(nme)
    assert cut[0] == 0 and cut[ge] == nt * U and all(cut[w] <= cut[w + 1] for w in range(ge))
    own = [[] for _ in range(nt)]
    for w in range(ge):
        u = cut[w]
        while u < cut[w + 1]:
            t = u // U
            own[t].append(w)
            u = min(cut[w + 1], (t + 1) * U)
    for t in range(nt):
        assert own[t] == list(range(tw[t][0], tw[t][0] + tw[t][1])), (t, own[t], tw[t])
    return True


# ------------------------------------------------------------------------------ lock-step row pieces
# ZMoeConfig.lock_on (OFF by default).  On real prefill routing a few experts hold several shares of work each.  The
# cut by work splits their tiles between neurons (K seams: every rank of such a tile streams the expert's weights
# from a different unit on and writes its own slab).  With lock_on such a HOT expert is cut BY ROWS instead, into k
# whole pieces of about one share each (whole 16-row blocks, heights within one block of each other); every piece is
# an ordinary tile with fewer rows, the k pieces are the tiles of k CONSECUTIVE ranks (ranks of an XCD are contiguous:
# xcd_rank) and the only thing those ranks do, so all of them start the same weight stream at t = 0 (the XCD's cache
# serves the followers).  Every other expert stays on the COLD line, cut by work over the other ranks as
# ever.  A row seam keeps every neuron's chain whole and needs no partial sums between the pieces (disjoint rows).
#
# Rule R, evaluated on the device from the experts' row counts with integers only: sums and
# prefix sums over the experts, selects, no search.  cb(n) = cost blocks of a tile with n real 16-row blocks.
#   1. C0 = cost of the production tiles (nm blocks each, an expert's last one shorter), S0 = C0 / g the mean share.
#   2. Six candidate targets t = (j / 20) S0, j in LOCK_J.  The piece height of a target, in 16-row blocks, by linear
#      interpolation of cb: hb = n + (t - cb(n)) / (cb(n + 1) - cb(n)) = Hn / Hd (lock_target); no lock unless
#      cb(1) <= t <= cb(nm): a share below one block or above one full tile.
#      An expert of n rows gets k = round(n / (16 hb)) pieces; hot iff k >= 2; k at least ceil(blocks / nm) (a piece is
#      one tile); pieces of blocks // k or blocks // k + 1 blocks (lock_k, lock_split).
#      Kh = hot ranks = sum of k; rho = (cost of the cold tiles / (g - Kh)) / (cost of the hot pieces / Kh).
#   3. The candidate whose rho is nearest to the aim inside the window [lo, hi] of the cost model (lock_window; the
#      first of equals), with 1 <= Kh < g.  None: the production plan.  Also the production plan where it does not cut
#      by work: the count line (flat_rule), or tiles of near-equal cost that are no more than the ranks (the aligned grid).
#   4. Line: the hot pieces in expert order (ranks 0 .. Kh - 1, one tile each), then the cold tiles in expert order,
#      cut by work over the ranks Kh .. g - 1 (cut_table over g - Kh ranks, every rank offset by Kh).
# The six targets and the window LOCK_LO .. LOCK_HI with its aim 0.92 were chosen with a host planner on a first set
# of trace windows (rho aims below 1 there because a locked piece looked cheaper than the model says).  THE AIM
# BELONGS TO THE BUILD HEIGHT: in BM 128 builds the slowest rank of a locked plan is a hot one, and aim 1.00 (more
# and lower pieces) is 1 to 3 % faster than 0.92 at M 1280 to 2560 on 32 windows it was not chosen on (timed); in
# the BM 64 build (M 1024) it is 1 to 2 % slower.  So the production model carries LOCK_WIN8 from BM 128 on
# (model()); its window is inside the first one, so it locks no call that the first window leaves to the
# production plan.  Rational arithmetic is exact here where the host planner used floats.
LOCK_J = (19, 20, 21, 22, 23, 24)  # candidate targets, in 1 / 20 of the mean share
LOCK_LO, LOCK_AIM, LOCK_HI = 40, 46, 53  # rho in 1 / 50: 0.80, 0.92, 1.06 (rule R; builds below BM 128)
LOCK_WIN8 = (44, 50, 53)  # builds of BM 128 and up: 0.88, 1.00, 1.06
LOCK_W = 2  # dwords [LOCK_W ..) of the num_valid buffer: what the lock sorter leaves for the plan tail and the tests:
#             [2] Kh (0: the production plan), [3] chosen candidate + 1 (0: none), [4] C0, [5] production tiles,
#             [6] costliest production tile, [7] bit 0 count line, bit 1 near-equal, bit 2 production kept for those,
#             [8] cost of the hot pieces, [9] cost of the cold tiles (chosen candidate), [10] tiles of the line
LOCK_WORDS = 9


def lock_cb(U, nm, m):
    """cb[n] = cost blocks of a tile with n real 16-row blocks (cb[0] = 0)."""
    return [0] + [cost_blocks(n, U, m) for n in range(1, nm + 1)]


def lock_cbsel(n, cb, nm, sel=lambda c, a, b: a if c else b, k=int):
    """cb[n] for 1 <= n <= nm, else 0 (a select chain on the device)."""
    c = k(0)
    for i in range(1, nm + 1):
        c = sel(n == k(i), k(cb[i]), c)
    return c


def lock_expert(cnt, cb, nm, sel=lambda c, a, b: a if c else b, k=int):
    """Rows of an expert -> (real 16-row blocks, production tiles, their cost, the costliest of them)."""
    nb = (cnt + k(15)) // k(16)
    full = nb // k(nm)
    rem = nb - full * k(nm)
    cr = lock_cbsel(rem, cb, nm, sel, k)
    return nb, full + sel(rem > k(0), k(1), k(0)), full * k(cb[nm]) + cr, sel(full > k(0), k(cb[nm]), cr)


def lock_target(C0, j, g, cb, nm, sel=lambda c, a, b: a if c else b, k=int):
    """Target (j / 20) C0 / g -> (ok, Hn, Hd).  The piece height is Hn / Hd 16-row blocks (1 <= Hn / Hd <= nm
    when ok), and ok says that the target is neither below one block nor above a full tile.  It needs nm >= 2."""
    Tn, Td = C0 * k(j), k(20) * g
    ok = (k(cb[1]) * Td <= Tn) & (Tn <= k(cb[nm]) * Td)
    ns, cn, D = k(1), k(cb[1]), k(cb[2] - cb[1])
    for n in range(2, nm):
        hit = k(cb[n]) * Td <= Tn
        ns, cn, D = sel(hit, k(n), ns), sel(hit, k(cb[n]), cn), sel(hit, k(cb[n + 1] - cb[n]), D)
    Hd = D * Td
    return ok, ns * Hd + Tn - cn * Td, Hd


def lock_k(cnt, tiles, ok, Hn, Hd, sel=lambda c, a, b: a if c else b, mx=max, k=int):
    """The number of pieces of an expert with cnt rows and `tiles` production tiles, which is
    round(cnt Hd / (16 Hn)) computed exactly (in 32-bit arithmetic, see lock_fits), but not less than
    `tiles`.  0 means cold (a rounded value below two, or no lock)."""
    a = cnt // k(16)
    b = cnt - a * k(16)
    k0 = (a * Hd + (b * Hd + k(8) * Hn) // k(16)) // mx(Hn, k(1))
    return sel(ok & (k0 >= k(2)), mx(k0, tiles), k(0))


def lock_split(nb, kk, mx=max, k=int):
    """nb blocks in kk pieces -> (q, m): the first m pieces have q + 1 blocks, the others q (kk = 0: q = nb, m = 0)."""
    q = nb // mx(kk, k(1))
    return q, nb - q * mx(kk, k(1))


def lock_hot_cost(nb, kk, cb, nm, sel=lambda c, a, b: a if c else b, mx=max, k=int):
    """Model cost of the kk row pieces of an expert with nb blocks (kk = 0: 0)."""
    q, m = lock_split(nb, kk, mx, k)
    return sel(kk > k(0), m * lock_cbsel(q + k(1), cb, nm, sel, k) + (kk - m) * lock_cbsel(q, cb, nm, sel, k), k(0))


def lock_window(m):
    """(lo, aim, hi) of the balance rho, in 1 / 50, of a cost model."""
    return tuple(m.lock) if getattr(m, "lock", None) else (LOCK_LO, LOCK_AIM, LOCK_HI)


def lock_pick(cands, g, sel=lambda c, a, b: a if c else b, k=int, wide=int, win=(LOCK_LO, LOCK_AIM, LOCK_HI)):
    """cands: per target (ok, Kh, hot cost, cold cost) -> the index of the target whose rho is nearest to the aim
    inside the window (the first of equals), -1: none.  The comparison is exact because
    rho = 50 CC Kh / (HC (g - Kh)) in 1 / 50 is compared as a fraction (wide: 64-bit integers on the device).
    win = (lo, aim, hi) in 1 / 50."""
    best, nb_, db_ = k(-1), wide(0), wide(1)
    for i, (ok, Kh, HC, CC) in enumerate(cands):
        N = wide(50) * wide(CC) * wide(Kh)
        D = wide(HC) * wide(g - Kh)
        valid = ok & (Kh >= k(1)) & (Kh < g) & (wide(win[0]) * D <= N) & (N <= wide(win[2]) * D)
        d = N - wide(win[1]) * D
        d = sel(d < wide(0), wide(0) - d, d)
        take = valid & ((best < k(0)) | (d * db_ < nb_ * D))
        best, nb_, db_ = sel(take, k(i), best), sel(take, d, nb_), sel(take, D, db_)
    return best


def lock_piece(r, q, m, k=int, sel=lambda c, a, b: a if c else b, mx=max):
    """Row r of a hot expert (pieces of q + 1 blocks, then of q; m of the former) -> (piece, row inside the piece)."""
    b = r // k(16)
    thr = m * (q + k(1))
    late = b >= thr
    num = sel(late, b - thr, b)
    den = mx(sel(late, q, q + k(1)), k(1))
    i0 = num // den
    return sel(late, m, k(0)) + i0, (num - i0 * den) * k(16) + (r - b * k(16))


def lock_fits(M, g, cb, nm, n_tiles):
    """The 32-bit arithmetic of lock_k and the 64-bit arithmetic of lock_pick hold for calls of M tokens on a grid of
    g.  This is a closed form of the call's size, and the host op switches the rule off for a call that fails it."""
    dmax = max(cb[n + 1] - cb[n] for n in range(1, nm)) if nm >= 2 else 0
    c_ub = n_tiles * cb[nm]
    return (nm >= 2 and dmax > 0 and all(cb[n + 1] > cb[n] for n in range(1, nm)) and (M // 16 + 2 + nm) * dmax * 20 * g < 2**31 and 24 * c_ub < 2**31
            and max(50 * c_ub * g, 53 * g * g * cb[nm]) * g * g * cb[nm] < 2**62)  # fmt: skip


def lock_rule(cnt, U, nm, g, m):
    """Host mirror of the rule (the lock sorter evaluates the same expressions on DSL values).  cnt[e] = rows of
    expert e.  -> dict: sel (index into LOCK_J; -1: the production plan), k[e] pieces (0: cold), kh, and what the
    device leaves in the LOCK_W words."""
    cb = lock_cb(U, nm, m)
    ex = [lock_expert(c, cb, nm) for c in cnt]
    nb, tiles, cost = [x[0] for x in ex], [x[1] for x in ex], [x[2] for x in ex]
    C0, nt0, cmax0 = sum(cost), sum(tiles), max([x[3] for x in ex], default=0)
    flat0 = bool(flat_rule(nt0, U, g, C0, cmax0, m.flat))
    near0 = bool(near_equal(nt0, C0, cmax0, m.flat))
    keep = flat0 or (near0 and nt0 <= g)  # production does not cut by work here
    cands, ks = [], []
    for j in LOCK_J:
        ok, Hn, Hd = lock_target(C0, j, g, cb, nm) if nm >= 2 else (False, 1, 1)
        kj = [lock_k(c, t, ok, Hn, Hd) for c, t in zip(cnt, tiles)]
        ks.append(kj)
        cands.append((ok, sum(kj), sum(lock_hot_cost(b, kk, cb, nm) for b, kk in zip(nb, kj)), sum(c for c, kk in zip(cost, kj) if kk == 0)))
    pick = lock_pick(cands, g, win=lock_window(m))
    sel = -1 if keep else pick
    kf = ks[sel] if sel >= 0 else [0] * len(cnt)
    kh = sum(kf)
    return dict(sel=sel, pick=pick, k=kf, kh=kh, C0=C0, nt0=nt0, cmax0=cmax0, flat0=flat0, near0=near0, keep=keep, cands=cands, nb=nb, tiles=tiles,
                hc=cands[sel][2] if sel >= 0 else 0, cc=cands[sel][3] if sel >= 0 else 0)  # fmt: skip


def lock_tiles(cnt, nm, kf):
    """The line of a plan: [(expert, rows)] of every tile, the hot pieces first (expert order), then the cold tiles
    (expert order), and base[e] = the line index of expert e's first tile (-1: no rows)."""
    bm = 16 * nm
    hot, cold, hb, cbs = [], [], {}, {}
    for e, n in enumerate(cnt):
        if n == 0:
            continue
        if kf[e]:
            q, m = lock_split((n + 15) // 16, kf[e])
            hb[e] = len(hot)
            done = 0
            for i in range(kf[e]):
                rows = min(16 * (q + (1 if i < m else 0)), n - done)
                done += rows
                hot.append((e, rows))
            assert done == n
        else:
            cbs[e] = len(cold)
            cold += [(e, min(bm, n - r0)) for r0 in range(0, n, bm)]
    base = [hb[e] if e in hb else len(hot) + cbs[e] if e in cbs else -1 for e in range(len(cnt))]
    return hot + cold, len(hot), base


def cut_header(nme, U, g, m):
    """Header words 2 and 3 of the plan kernel's cut table for the tiles nme on g ranks: (bit 0 count line | bit 1
    tiles of near-equal cost, C)."""
    c = [cost_blocks(n, U, m) for n in nme]
    nt, C, cmax = len(c), sum(c), max(c, default=0)
    flat = bool(flat_rule(nt, U, g, C, cmax, m.flat))
    return (1 if flat else 0) | (2 if near_equal(nt, C, cmax, m.flat) else 0), nt if flat else C


def lock_table(cnt, U, nm, g, m):
    """Host mirror of the lock sorter + plan tail: cnt[e] = rows of expert e -> dict with the rule's result (lock_rule),
    tiles = the line [(expert, rows)], base[e], ge, cut[0 .. ge] (units), tw[tile] = (first writer, writers), and
    hdr = the four header words of the cut table."""
    r = lock_rule(cnt, U, nm, g, m)
    tiles, kh, base = lock_tiles(cnt, nm, r["k"])
    nme = [(rows + 15) // 16 for _, rows in tiles]
    if kh:
        gec, cc, twc = cut_table(nme[kh:], U, g - kh, m)
        fl, C = cut_header(nme[kh:], U, g - kh, m)
        ge = kh + gec
        cut = [t * U for t in range(kh)] + [kh * U + c for c in cc[:gec]] + [len(tiles) * U]
        tw = [(t, 1) for t in range(kh)] + [(kh + wf, nw) for wf, nw in twc]
        hdr = [ge, g, (fl & 1) | 4, C]
    else:
        ge, cut, tw = cut_table(nme, U, g, m)
        fl, C = cut_header(nme, U, g, m)
        hdr = [ge, g, fl, C]
    r.update(tiles=tiles, base=base, nme=nme, ge=ge, cut=cut, tw=tw, hdr=hdr)
    return r


def lock_sorted(ids, w_bits, cnt_mask, nm, kf, M, K):
    """Host mirror of the lock sorter's output.  ids[t][s]: expert of route (t, s) (a route whose expert is not
    enabled, cnt_mask[e] == 0, or out of range has no row); w_bits[t][s]: its weight (any value type).
    -> (sorted_ids, sorted_w, sorted_e (expert of every tile), pos {(t, s): sorted position}).  The rows of an
    expert are in token order, and padding rows carry (K << 24) | M and weight 0."""
    E, bm = len(cnt_mask), 16 * nm
    rows = [[] for _ in range(E)]
    for t in range(M):
        for s in range(K):
            e = ids[t][s]
            if 0 <= e < E and cnt_mask[e]:
                rows[e].append((t, s))
    cnt = [len(r) for r in rows]
    tiles, kh, base = lock_tiles(cnt, nm, kf)
    sid = [(K << 24) | M] * (len(tiles) * bm)
    sw = [0] * (len(tiles) * bm)
    pos = {}
    for e in range(E):
        if cnt[e] == 0:
            continue
        q, m = lock_split((cnt[e] + 15) // 16, kf[e])
        for r, (t, s) in enumerate(rows[e]):
            if kf[e]:
                i, ro = lock_piece(r, q, m)
                p = (base[e] + i) * bm + ro
            else:
                p = base[e] * bm + r
            sid[p], sw[p], pos[t, s] = (s << 24) | t, w_bits[t][s], p
    return sid, sw, [e for e, _ in tiles], pos


# ------------------------------------------------------------- hot_even: an expert's rows evenly over its tiles
# ZMoeConfig.hot_even (on by default where the build can take it: hot_ok).  The sorter lays an expert's rows as full
# tiles and a rest: 64 + 2 rows are a tile of four 16-row blocks and one of one.  Both read the expert's weights, on
# neighboring ranks of one XCD, from t = 0; the short one sweeps its K steps faster (one MFMA block per fragment
# instead of four) and runs away, so the second reader never finds the first one's lines in the XCD's cache: the
# weights of such a HOT expert cross from memory once per tile.  With hot_even an expert of k >= 2 tiles lays row r
# (token order) as row r // k of its tile r % k: k tiles of cnt // k or cnt // k + 1 rows, the same real blocks
# (but for a count that straddles a block: 65 rows are 33 + 32), which sweep in step.  Same tiles, same line, same
# ranks; only where a row sits changes.  It is laid ONLY in a call whose compute launch takes the aligned grid (the
# rule's grid, no more tiles than workgroups: every piece a whole slice of ONE tile, as without the flag), so no cut
# moves and the bits of y are those of the build without the flag: a row's arithmetic does not depend on its place in
# a tile, and a reducer adds the routes of a token in slot order whatever their tiles are.
HOT_KMAX = 255  # tiles of an expert that are laid evenly, at most (more: the sorter's layout)
HOT_AUTO = 1 << 30  # bit of the plan kernel's grid argument: the compute launch behind this plan runs the rule's grid (g = None)


def hot_ok(nm, U, m):
    """A build can take hot_even when its tiles are of near-equal cost whatever their real blocks are.  The grid
    rule's condition `near` (near_equal) then holds in every call, and the plan kernel decides `aligned` from the
    tile count alone."""
    c = [cost_blocks(n, U, m) for n in range(1, nm + 1)]
    return nm >= 2 and max(c) * 1024 <= min(c) * m.flat


def hot_shift(BM):
    """S of the division by multiply and shift, r // k = (r inv) >> S with inv = hot_inv(k, S).  The division is
    exact and r inv is below 2^31, for every 1 <= k <= HOT_KMAX and 0 <= r <= k BM (a test checks every such pair)."""
    return 30 - (BM.bit_length() - 1)


def hot_inv(k, S, kc=int):
    return (kc(1 << S) + k - kc(1)) // k


def hot_div(r, k, inv, S, kc=int):
    """r -> (r // k, r % k) (hot_shift)."""
    q = (r * inv) >> kc(S)
    return q, r - q * k


def hot_quot(c, k, BM, sel=lambda c, a, b: a if c else b, kc=int):
    """c // k for 0 <= c <= k BM (BM a power of two), without a division.
    The bits of the quotient are found from the top."""
    q, b = kc(0), BM
    while b:
        q = sel((q + kc(b)) * k <= c, q + kc(b), q)
        b >>= 1
    return q


def hot_aligned(nt, g, auto, U, cus, seam, sel=lambda c, a, b: a if c else b, k=int):
    """The compute kernel's grid rule for a sorter plan of nt tiles of near-equal cost (`al` in kernel/compute.py,
    host mirror grid_slices).  It says whether the launch takes the aligned grid.
    These are the kernel's own expressions, with its division g // nt written as compares
    (kf >= 2^j: nt 2^j <= g; kf == 3: 3 nt <= g < 4 nt)."""
    kq = k(1)
    for j in range(1, U.bit_length()):
        kq = sel(nt * k(1 << j) <= g, k(1 << j), kq)
    if U >= 3:
        kq = sel((nt * k(3) <= g) & (nt * k(4) > g), k(3), kq)
    ge_a = nt * kq
    pays = (nt * (k(cus) - ge_a) * k(338)) < (k(seam) * (k(662 * cus) + k(338) * ge_a))
    return (auto != k(0)) & (nt > k(0)) & (nt <= g) & pays


def hot_even(cnt, BM, on=True):
    """An expert of cnt rows lays them evenly (on: the call does, hot_aligned)."""
    return bool(on) and 2 <= -(-cnt // BM) <= HOT_KMAX


def hot_rows(cnt, BM, on=True):
    """Rows of every tile of an expert of cnt rows (its ceil(cnt / BM) tiles)."""
    k = -(-cnt // BM)
    if hot_even(cnt, BM, on):
        return [cnt // k + (1 if j < cnt % k else 0) for j in range(k)]
    return [min(BM, cnt - j * BM) for j in range(k)]


def hot_pos(r, cnt, BM, on=True):
    """Row r of an expert of cnt rows (token order) -> its sorted position behind the expert's first row."""
    k = -(-cnt // BM)
    return (r % k) * BM + r // k if hot_even(cnt, BM, on) else r


def hot_sorted(ids, w_bits, cnt_mask, BM, M, K, on=True):
    """Host mirror of the one-launch plan's buffers in a hot_even build (on: the call lays hot experts evenly; else the
    sorter's layout).  ids[t][s]: expert of route (t, s) (not enabled, cnt_mask[e] == 0, or out of range: no row);
    w_bits[t][s] its weight -> (sorted_ids, sorted_w, sorted_e, pos {(t, s): sorted position}, real 16-row blocks of
    every tile).  The rows of a tile are in token order, and padding rows carry (K << 24) | M and weight 0."""
    E = len(cnt_mask)
    rows = [[] for _ in range(E)]
    for t in range(M):
        for s in range(K):
            e = ids[t][s]
            if 0 <= e < E and cnt_mask[e]:
                rows[e].append((t, s))
    sid, sw, se, pos, nme = [], [], [], {}, []
    for e in range(E):
        c = len(rows[e])
        if c == 0:
            continue
        base = len(sid)
        tr = hot_rows(c, BM, on)
        sid += [(K << 24) | M] * (len(tr) * BM)
        sw += [0] * (len(tr) * BM)
        se += [e] * len(tr)
        nme += [(x + 15) // 16 for x in tr]
        for r, (t, s) in enumerate(rows[e]):
            p = base + hot_pos(r, c, BM, on)
            sid[p], sw[p], pos[t, s] = (s << 24) | t, w_bits[t][s], p
    return sid, sw, se, pos, nme
