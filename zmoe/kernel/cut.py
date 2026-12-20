"""The cut of Z-MoE by work: pure integer arithmetic, shared by the plan kernel (kernel/plan_kernels.py emits the same
expressions on DSL values) and the host mirror below, which the tests compare with the device.  No flydsl import.

Cost line.  A piece (u units of a tile with n real 16-row blocks) costs F(n) + u v(n) (F: the fixed part of a piece:
its slab stores, the prologues of its down passes, the restart of its gate / up passes; v: one unit; both from a
CostModel, see model()).  A whole tile is c(n) = F(n) + U v(n), expressed in integer cost blocks (a tile of one row
block = QB blocks).  P = prefix sum of c over the tiles in sorter order, C = P[tiles].

Cut rule (closed form per rank w, one inequality):
    x_w = w C / g                                  ideal cut on the cost line
    tile t = the tile with P[t] <= x_w < P[t+1],   d = x_w - P[t]
    d < SNAP(n_t)           -> cut at the start of tile t          (whole tiles on both sides)
    c_t - d <= SNAP(n_t)    -> cut at the end of tile t
    else                    -> cut inside the tile at unit floor(d U / c_t)   (a seam: one more piece)
SNAP(n) = snap_f F(n) + snap_s C / g (in 1 / 1024, from the model): a cut inside a tile costs one more piece (F(n),
plus one more writer for the reducers and more slab traffic for everybody, which grow with the share); moving the cut
to the boundary moves at most SNAP of work to the neighbor.  Each cut is snapped on its own from its ideal position,
so the error of a share is bounded by 2 SNAP and never accumulates.  SNAP is capped at a third of the share (no rank
is emptied by two snaps).  Tiles that all cost the same are not snapped: the cut is then exactly the equal-unit cut
w T // ge (the one the direct plan of the compute kernel uses, so both plans give the same bits).

All positions are kept as integers in units of 1 / ge cost block: x_w -> w C, P[t] -> P[t] ge.  The plan kernel
evaluates the rule per TILE (which ranks have their ideal cut inside me: w in [ceil(P[t] ge / C), ceil(P[t+1] ge / C)))
and scatters cut[w]; that is the inverse of the prefix sum without a table and without a search.
"""

QB = 32  # cost blocks of a whole tile with one real 16-row block


class CostModel:
    """What the cut needs to know about cost: f(n) = fixed part of a piece of a tile with n real 16-row blocks,
    v(n) = one unit of it (any common scale: only ratios enter), and two thresholds in 1 / 1024:
    snap_f (of f(n)) + snap_s (of the share C / ge) = how far a cut is moved to avoid a seam; flat = how much
    costlier than the mean the costliest tile may be for whole-tile shares (count line, aligned grid rule)."""

    def __init__(self, f, v, snap_f=1536, snap_s=0, flat=1434, name="", dshare=379, chain_k=1024, lock=None):
        self.f, self.v, self.snap_f, self.snap_s, self.flat, self.name = f, v, snap_f, snap_s, flat, name
        # lock-step row pieces (ZMoeConfig.lock_on): (lo, aim, hi) of the balance rho in 1 / 50; None: LOCK_LO, LOCK_AIM,
        # LOCK_HI below.  Like v it belongs to the kernel build: model() sets LOCK_WIN8 for BM 128 and up.
        self.lock = lock
        # chain seams (ZMoeConfig.chain_on): dshare / 1024 = the down projection's share of a whole tile
        # (measured 0.37 at every block count, BM 128); chain_k / 1024 = how much of (share - lump) the part of a tile
        # that another rank must publish may take for the tile to be cut with a chain seam (1024: no wait by the model)
        self.dshare, self.chain_k = dshare, chain_k

    def but(self, **kw):
        d = dict(f=self.f, v=self.v, snap_f=self.snap_f, snap_s=self.snap_s, flat=self.flat, name=self.name, dshare=self.dshare, chain_k=self.chain_k, lock=self.lock)
        d.update(kw)
        return CostModel(**d)


def model(H, bpe, nm):  # noqa: ARG001
    """The production model: the one fitted on DeepSeek-V3 with MXFP4 weights on the MI355X.
    F = 10 + 30 n microseconds; v = 28 + 0.5 n^2 microseconds per unit in builds up to BM 64, 17.5 + 3.5 n + 0.25 n^2
    at BM 128 and up (the per-unit cost belongs to the kernel build).  Only ratios enter, and both F and v scale with
    H, so H and the bytes per weight element are not used.  What is fitted: the five coefficients, the snap distance
    1.5 F and the count-line threshold 1.4.  Measured on the first system against a model made only of quantities of
    the problem (model_physical): 2.2 to 3.5 % better on DeepSeek-V3 (a second measurement, on other trace windows:
    2.6 to 3.2 %); on its TP8 shard (I = 256) the mean difference is within +-2.5 % with either sign (-0.8 / -2.5 %
    in the first measurement, +1.1 / +0.1 % in the second) but single points move 16 to 27 % either way; +-1 % on
    Qwen3-30B-A3B; halving or doubling one constant moves the mean by 6 % at most and single points by more."""
    v = (lambda n: 112 + 2 * n * n) if nm < 8 else (lambda n: 70 + 14 * n + n * n)
    # lock: the balance window of the lock-step rule (lock_on only; nothing else reads it): LOCK_LO .. LOCK_HI below
    # BM 128, aim 1.00 from BM 128 on (LOCK_WIN8; the comment above LOCK_J has the reason)
    return CostModel(lambda n: 40 + 120 * n, v, name="fit37", lock=None if nm < 8 else LOCK_WIN8)


def model_fit37(nm):
    return model(0, 0, nm)


def model_physical(H, bpe):
    """A model from quantities of the problem and one constant only; NOT used in production.  Per
    unit of 64 neurons the kernel streams 192 H weights (64 gate and 64 up rows of H, 64 columns of the H down rows) of
    bpe bytes each (MXFP4: 1/2 + 1/32; bf16: 2) and does 192 H multiply-adds per real row, 16 n rows; a piece stores
    16 n rows of H fp32 partials to its slab, which a reducer loads again:
        v(n) = 192 H (bpe + 16 n MA)          f(n) = 2 x 64 n H   (bytes)
    MA is the model's constant: the bytes it charges for one multiply-add (`ma` below is 16 MA)."""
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
    """Ranks that get work: the share C / ge is at least one unit of the most expensive tile, so two neighboring
    cuts inside one tile are at least one unit apart (equal tiles: min(g, units)).  (mx, mn, k, sel: the DSL's
    max / min / constant / select when traced for the device.)"""
    return mx(k(1), mn(g, (C * U) // mx(cmax, k(1))))


def snap_dist(C, ge, snk, snap_s, mn=min, k=int):
    """SNAP in units of 1 / ge cost block."""
    return mn((snk * ge) // k(1024) + (C * k(snap_s)) // k(1024), C // k(3))


def cut_in_tile(D, c, ge, U, th, sel=lambda c, a, b: a if c else b, k=int):
    """Offset D (1 / ge blocks, 0 <= D < c ge) of an ideal cut inside a tile of cost c -> the unit [0, U] it is cut at."""
    return sel(D < th, k(0), sel(c * ge - D <= th, U, (D * U) // (c * ge)))


def flat_rule(nt, U, g, C, cmax, flat, mx=max, mn=min, k=int):
    """The count line (every tile the same length) hands out whole tiles with no seam when the tiles are a multiple
    of the ranks.  It is kept while the costliest tile is within flat / 1024 of the mean tile: cutting by work there
    puts a seam into nearly every rank, which costs every share about 7 % (slab traffic), F and a reducer round
    (measured: +9 % at one tile per rank)."""
    gf = mx(k(1), mn(g, nt * U))
    return (nt % gf == k(0)) & near_equal(nt, C, cmax, flat, k)


def near_equal(nt, C, cmax, flat, k=int):
    """The costliest tile is within flat / 1024 of the mean tile.  Only then may the grid rule (fewer workgroups, each
    a power-of-two slice of ONE tile: docs/02-the-idea.md) replace the cut by work: with unequal tiles it leaves the
    heavy ones to single workgroups (measured: M 1024 real prefill routing at BM 128, 2018 microseconds against
    1409)."""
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
    """Properties the kernel relies on: the cuts are monotone and cover every unit once; tile t is written by exactly
    the ranks tw[t] = (wf, nw), each of them with at least one unit of it (the reducer reads slab tile + w for all)."""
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


# --------------------------------------------------------------------------------------------- chain seams
# With ZMoeConfig.chain_on a tile that is cut between ranks may keep ONE down projection and ONE slab: every rank
# computes gate / up and the activation of its own units and publishes h; the tile's OWNER waits for the others' early
# flags and runs the down projection over all of the tile's neurons.  On the cost line such a tile is U units of
# gate / up, G / U each, followed by one indivisible LUMP d = dshare c (the down sweeps and the slab), c = G + d.
# The owner is the rank that holds the lump: the LAST rank of the tile.  So an owner only ever waits for lower ranks
# (liveness for any grid, kernel/zmoe.py), a rank owns at most one tile it waits for and publishes at most one part.
#
# The lump cannot start before the last published part of the tile's h is there.  A rank publishes in front of
# everything else it does, so a part of cost p is there at time p; the owner reaches its lump at s - d (s = C / g, the
# share; the lump is the last thing it does).  A chain seam is free of waiting when   p <= s - d,   and this is the
# rule, one inequality per tile (chain_k / 1024 scales its right-hand side):
#   one cut inside the tile, at offset D:   min(D, G) <= s - d   -> chain seam: cut at unit round(D U / G); D in the
#       lump: all units in front of the cut; in the lump's second half: the cut moves to the end of the tile (no seam).
#   several cuts inside the tile: the ranks between two cuts publish a whole share, and s <= s - d never holds: K
#       seams (unless chain_k makes it hold: then every cut is a chain cut and the rank behind the last one owns).
#   otherwise a K seam: the rule of cut_table (cut_in_tile with its snap), every piece its own down projection and slab.
# No snap constant: a chain seam costs a fence and one flag poll (measured: 2 to 3 microseconds), and the lump rounds
# by itself.
# Every cut carries its kind in the top bits of its table word (CM_SH):
#   0  nothing: a tile boundary or a K seam
#   1  the last chain cut of a tile: the rank BEHIND the cut owns the tile (cut - 1) // U; the rank in front publishes
#   3  a chain cut that another one follows inside the tile: the rank in front publishes; the rank behind lies inside
# and the tile's word for the reducers stays (first writer, writers): (owner, 1) for a chain tile.
CM_SH = 28


def lump_blocks(n, U, m):
    """The down projection of a whole tile with n real row blocks (and its slab), in cost blocks: at least 1, less
    than the tile."""
    c = cost_blocks(n, U, m)
    return max(1, min(c - 1, (c * m.dshare + 512) // 1024))


def chain_kind(nc, D1, c, dl, ge, C, chain_k, mn=min, k=int):
    """Tile of cost c, lump dl, with nc cuts inside, the first at offset D1 (1 / ge blocks; a share is C) -> the
    tile is cut with chain seams.  No division: the right-hand side may be negative."""
    R = (C - dl * ge) * k(chain_k)  # (share - lump) chain_k, against 1024 x the published part
    return (nc >= k(1)) & (mn(D1, (c - dl) * ge) * k(1024) <= R) & ((nc == k(1)) | (C * k(1024) <= R))


def chain_cut(D, c, dl, ge, U, C, last, sel=lambda c, a, b: a if c else b, mn=min, k=int):
    """A cut at offset D of a tile cut with chain seams -> (unit [0, U], kind bits of the cut, 1 if the rank behind
    this cut owns the tile).  last: no cut follows inside the tile."""
    G, dg = (c - dl) * ge, dl * ge
    late = (D >= G) & (k(2) * (D - G) >= dg)  # second half of the lump: the cut is the end of the tile
    lastc = (last != k(0)) | ((D + C >= G) & (k(2) * (D + C - G) >= dg))  # ... and so is the next cut: this is the last chain cut
    a = sel(D < G, mn((k(2) * D * U + G) // (k(2) * G), U), U)
    km = sel(late | (a == k(0)), k(0), sel(lastc, k(1), k(3)))  # (unit 0: the rank behind starts with the tile)
    return a, km, sel(late, k(0), sel(lastc, k(1), k(0)))


def plan_table(nme, U, g, m, chain=False):
    """Host mirror of the plan kernel -> (ge, cut, kinds, tw): cut[w] in units, kinds[w] the chain kind of cut w
    (all 0 without chain), tw[t] = (first writer, writers)."""
    ge, cut, tw = cut_table(nme, U, g, m)
    kinds = [0] * (ge + 1)
    nt = len(nme)
    c = [cost_blocks(n, U, m) for n in nme]
    C = sum(c)
    if not chain or nt == 0 or flat_rule(nt, U, g, C, max(c), m.flat):
        return ge, cut, kinds, tw
    P = [0]
    for x in c:
        P.append(P[-1] + x)
    for t in range(nt):
        lo, hi = cdiv(P[t] * ge, C), cdiv(P[t + 1] * ge, C)
        dl = lump_blocks(nme[t], U, m)
        if not chain_kind(hi - lo, lo * C - P[t] * ge, c[t], dl, ge, C, m.chain_k):
            continue
        own = lo - 1  # no cut holds the lump: the rank in front of the first cut has the whole tile
        for w in range(lo, hi):
            a, km, o = chain_cut(w * C - P[t] * ge, c[t], dl, ge, U, C, int(w == hi - 1))
            cut[w], kinds[w] = t * U + a, km
            own = w if o else own
        tw[t] = (own, 1)
    return ge, cut, kinds, tw


def chain_pieces(w, ge, cut, kinds, U):
    """What rank w does, in the kernel's order -> [(tile, a, b, mode, wait)]:
    mode 1: gate / up only, h published, then the rank's early flag;
    mode 0: a piece with its own down projection (whole tile or K seam);
    mode 2: the owner of a chain tile: gate / up of [a, b) (possibly empty), the wait for the early flags of the
            ranks `wait` (those below it that hold units of the tile), the down projection of the whole tile.
    The same arithmetic as the compute kernel."""
    u, u1, mL, mR = cut[w], cut[w + 1], kinds[w], kinds[w + 1]
    out = []
    tB = max(u1 - 1, 0) // U
    rp = max(u, tB * U)  # start of the part published
    if mR != 0 and rp < u1:
        out.append((tB, rp - tB * U, u1 - tB * U, 1, None))
    x = (max(u - 1, 0) // U + 1) * U if mL == 1 else u
    m1 = rp if mR != 0 else u1
    while x < m1:
        st = x // U
        b = min(m1, (st + 1) * U) - st * U
        out.append((st, x - st * U, b, 0, None))
        x = st * U + b
    if mL == 1:
        tA = (u - 1) // U
        out.append((tA, u - tA * U, U, 2, [r for r in range(max(0, w - 255), w) if max(cut[r], tA * U) < min(cut[r + 1], (tA + 1) * U)]))
    return out


def check_chain(nme, U, ge, cut, kinds, tw):
    """Properties the kernel relies on: the cuts are monotone; the pieces the ranks derive cover every unit once; a
    tile either has a down projection by every rank that holds units of it over exactly those units (whole tile or K
    seams; writers = tw[t]) or exactly one over the whole tile by its owner tw[t] = (owner, 1); an owner waits for
    exactly the other ranks that hold units of the tile, all of them LOWER ranks, each of which publishes that part in
    front of everything else it does (nothing waits in front of an early flag: the wait graph has depth 1); a rank
    publishes at most one part, owns at most one tile it waits for, and does that last."""
    nt = len(nme)
    assert cut[0] == 0 and cut[ge] == nt * U and all(cut[w] <= cut[w + 1] for w in range(ge)) and kinds[0] == 0 and kinds[ge] == 0
    units = [[0] * U for _ in range(nt)]
    kd, own, pub, waits = [[] for _ in range(nt)], [[] for _ in range(nt)], [[] for _ in range(nt)], []
    for w in range(ge):
        ps = chain_pieces(w, ge, cut, kinds, U)
        assert sum(b - a for _, a, b, *_ in ps) == cut[w + 1] - cut[w], (w, ps)
        modes = [p[3] for p in ps]
        assert modes == sorted(modes, key=lambda m: (1, 0, 2).index(m)) and modes.count(1) <= 1 and modes.count(2) <= 1, (w, ps)
        for t, a, b, m, wt in ps:
            assert 0 <= a <= b <= U and (a < b or m == 2), (w, ps)
            for x in range(a, b):
                units[t][x] += 1
            if m == 1:
                pub[t].append(w)
            elif m == 0:
                kd[t].append((w, a, b))
            else:
                own[t].append(w)
                waits.append((w, t, wt))
    for t in range(nt):
        assert units[t] == [1] * U, (t, units[t])
        if own[t]:
            assert len(own[t]) == 1 and not kd[t] and tw[t] == (own[t][0], 1), (t, own[t], kd[t], tw[t])
        else:
            assert not pub[t] and [w for w, _, _ in kd[t]] == list(range(tw[t][0], tw[t][0] + tw[t][1])), (t, kd[t], tw[t], pub[t])
    for w, t, rs in waits:
        assert rs == pub[t] and all(r < w for r in rs), (w, t, rs, pub[t])  # exactly the publishers of the tile, all below the owner
    return True


# --------------------------------------------------------------------------------- equal-TIME shares
# ZMoeConfig.bal_on (OFF by default; needs chain_on).  Work-centric means equal TIME per workgroup.  With bal_on the
# rank of a workgroup is its launch id (rotated by r0, below), so rank w runs on XCD (w + r0) % 8 (launch ids go to
# the XCDs round-robin: launch id -> XCD is id % XCDS), and the ideal cut of rank w is not w C / ge but
#     x_w = C A(w) / A(ge),   A(w) = sum of phi[XCD of rank v] over the ranks v < w
# phi[0..7]: the speed factors of the 8 XCDs, integers of scale BAL_SC (1.0), read by the plan kernel from 8 words
# of device memory.  A is periodic in w: closed form from w // 8, w % 8 and the 8 partial sums (Xc below); its
# inverse (which ranks have their cut inside a tile) is a division and 8 compares.  No search, no table of shapes.
# A cut that leaves the tile boundary is a chain seam (above): the rank in front publishes the first units of the
# tile, the rank behind owns its down projection.  Ranks alternate over the XCDs, so the offsets of the cuts from the
# tile boundaries do not accumulate: at one tile per rank they are the partial sums of (phi - mean) over at most 8
# ranks.  The lump of a tile is indivisible and sits at its end, so a cut can only be moved FORWARD from a tile
# boundary into the gate / up units of the next tile: the rotation r0 = the XCD behind the smallest partial sum makes
# every partial sum >= 0 (rank 0 can only be given more than a tile, never less).  Granule: one unit of gate / up
# (64 neurons), G / U of a tile (2 % at U = 32).
BAL_SC = 2048  # phi = BAL_SC: speed 1.0
BAL_LO, BAL_HI = BAL_SC * 13 // 16, BAL_SC * 19 // 16  # a factor is kept inside [0.8125, 1.1875]
BAL_CMAX = 100000  # cost blocks of a call above which the factors are not applied (32-bit arithmetic)
BAL_BIG = 0x7FFFFFFF
BAL_WORDS = 16  # the state buffer (i32): [0..7] phi; [8] feedback gain / 256; [9] feedback dead band / 65536;
#                 [10] feedback updates so far; [11] largest |mean busy / busy of an XCD - 1| x 65536 seen by the last
#                 plan; [12] the grid of the last plan (feedback only trusts busy words of a launch of the same grid)
BAL_GAIN, BAL_DEAD, BAL_UPD, BAL_DEV, BAL_G = 8, 9, 10, 11, 12


def bal_ok(C, cmax, ge, U, k=int):
    """The factors are applied: a share is at least 4 units of the costliest tile (so two neighboring cuts stay
    more than a unit apart with any factors in [BAL_LO, BAL_HI]) and the arithmetic stays below 2^31."""
    return (C * U >= k(4) * cmax * ge) & (C <= k(BAL_CMAX))


def bal_r0(phi, on, sel=lambda c, a, b: a if c else b, k=int, col=False):
    """Rotation: rank w = launch id (w + r0) % ge.  r0 = the XCD at which the partial sums of (phi - mean) are
    smallest, so that from there on every partial sum is >= 0 (0 when `on` is false: ge not a multiple of 8, a grid
    above the CUs, or factors not applied).  col (bal_col): the XCD at which they are LARGEST, so that every
    partial sum is <= 0: at one tile per rank every cut then lies in the lump of the tile in front of it."""
    S = phi[0]
    for j in range(1, 8):
        S = S + phi[j]
    p, best, r0 = k(0), k(0), k(0)
    for i in range(1, 8):
        p = p + k(8) * phi[i - 1] - S
        lt = (p > best) if col else (p < best)
        best, r0 = sel(lt, p, best), sel(lt, k(i), r0)
    return sel(on, r0, k(0))


# Column seam (ZMoeConfig.bal_col, with bal_on).  The gate / up units are a coarse and non-linear handle on time: a
# cut inside them breaks the gate / up passes of both ranks (measured).  The lump is not indivisible along
# its OUTPUT: the down projection of a tile is NCP column passes (H / (64 NBD) each), every one the same work, each
# writing its own columns of the tile's slab.  A chain tile with ONE cut, lying in its lump, is cut there: the rank
# in front computes gate / up of the whole tile, publishes h (fence + early flag) and runs the first NCP - k column
# passes; the rank behind runs the last k as the LAST thing it does, after the early flag of the rank in front, into
# the same slab (the front rank's: one slab per tile, the reducers are unchanged).  k = the part of the lump behind
# the ideal cut, rounded to column passes; kind of the cut word = 3 + k (1 <= k <= min(NCP - 1, 12)).  k = 0: the cut
# is the end of the tile; k = NCP (or above 12): the rank behind owns the whole lump (kind 1, as above).
COL_K0 = 3


def col_cut(D, c, dl, ge, ncp, km, o, on, sel=lambda c, a, b: a if c else b, mn=min, k=int):
    """A cut at offset D of a chain tile (the answer of chain_cut: kind km, owner flag o) -> (km, o) with the column
    seam where it applies (on: bal_col and the tile has one cut)."""
    G, dg = (c - dl) * ge, dl * ge
    kc = mn(((c * ge - D) * k(2) * ncp + dg) // (k(2) * dg), ncp)
    col = on & (D >= G) & (kc >= k(1)) & (kc <= mn(ncp - k(1), k(12)))
    return sel(col, k(COL_K0) + kc, km), sel(col, k(0), o)


def bal_rotate(phi, r0, sel=lambda c, a, b: a if c else b, k=int):
    """phi of the XCD of rank j = phi[(r0 + j) % 8]."""
    out = []
    for j in range(8):
        v = phi[j]
        for r in range(1, 8):
            v = sel(r0 == k(r), phi[(r + j) % 8], v)
        out.append(v)
    return out


def bal_x(phr, C, ge, wok, sel=lambda c, a, b: a if c else b, mn=min, mx=max, k=int, col=False):
    """-> (Xc[0..7], Xl[0..7]): the offset of the ideal cut of rank 8 q + j from 8 q C, in 1 / ge cost blocks (a share
    is C), for a full cycle of 8 ranks (Xc) and for the last, partial cycle of ge % 8 ranks (Xl: normalized to those
    ranks; BAL_BIG for j >= ge % 8).  wok false: j C (equal shares).  The division rounds the offsets up (col: down), the
    side the rotation puts them on, so that a partial sum of exactly 0 stays on the tile boundary."""
    cum = [k(0)]
    for j in range(7):
        cum.append(cum[-1] + phr[j])
    S = cum[7] + phr[7]
    q8 = mx((S + k(7 if col else 0)) // k(8), k(1))
    r = ge % k(8)
    cr = k(0)
    for j in range(1, 8):
        cr = sel(r == k(j), cum[j], cr)
    qr = mx(cr // mx(r, k(1)), k(1))
    Cc = sel(wok, C, k(0))
    Xc = [sel(wok, mn((cum[j] * Cc) // q8, k(8) * C), k(j) * C) for j in range(8)]
    Xl = [sel(k(j) < r, sel(wok, mn((cum[j] * Cc) // qr, r * C), k(j) * C), k(BAL_BIG)) for j in range(8)]
    return Xc, Xl


def bal_pos(w, Xc, Xl, C, ge, sel=lambda c, a, b: a if c else b, k=int):
    """Ideal cut of rank w (0 <= w <= ge), in 1 / ge cost blocks."""
    i = w % k(8)
    last = (w // k(8)) == (ge // k(8))
    xi = k(0)
    for j in range(1, 8):
        xi = sel(i == k(j), sel(last, Xl[j], Xc[j]), xi)
    return sel(w >= ge, ge * C, (w - i) * C + xi)


def bal_inv(q, Xc, Xl, C, ge, sel=lambda c, a, b: a if c else b, mn=min, mx=max, k=int):
    """The first rank whose ideal cut is at or behind position q (1 / ge cost blocks, 0 <= q <= ge C): a division
    and 8 compares."""
    C8 = k(8) * mx(C, k(1))
    cyc = mn(q // C8, ge // k(8))
    rem = q - cyc * C8
    last = cyc == (ge // k(8))
    n = k(0)
    for j in range(8):
        n = n + sel(sel(last, Xl[j], Xc[j]) < rem, k(1), k(0))
    return mn(cyc * k(8) + n, ge)


def bal_table(nme, U, g, m, phi, cus=256, ncp=None):
    """Host mirror of the plan kernel with bal_on -> (ge, cut, kinds, tw, r0, wok): as plan_table(chain=True), with
    the ideal cuts weighted by phi (8 integers of scale BAL_SC) and no count line (the cut is always by work).
    ncp (bal_col): real 16-row blocks of a tile -> column passes of its down projection."""
    nt = len(nme)
    if nt == 0:
        return 1, [0, 0], [0, 0], [], 0, False
    phi = [min(BAL_HI, max(BAL_LO, int(p))) for p in phi]
    c = [cost_blocks(n, U, m) for n in nme]
    P = [0]
    for x in c:
        P.append(P[-1] + x)
    C, cmax = P[-1], max(c)
    ge = workers(g, C, cmax, U)
    assert fits32(nt, U, g, cmax)
    wok = bool(bal_ok(C, cmax, ge, U))
    r0 = bal_r0(phi, wok and ge % 8 == 0 and g <= cus, col=ncp is not None)
    Xc, Xl = bal_x(bal_rotate(phi, r0), C, ge, wok, col=ncp is not None)
    X = lambda w: bal_pos(w, Xc, Xl, C, ge)  # noqa: E731
    equal = nt * cmax == C
    cut, kinds, tw = [None] * (ge + 1), [0] * (ge + 1), []
    cut[ge] = nt * U
    # bal_col: a cut that lies exactly on a tile boundary belongs to the tile in FRONT of it (as its end), so that at
    # one tile per rank every tile holds exactly one cut: the ranks of a tile are those with P ge < x_w <= (P + c) ge
    e = 1 if ncp is not None else 0
    cut[0] = 0
    for t in range(nt):
        th = 0 if equal else snap_dist(C, ge, snap_k(nme[t], U, m), m.snap_s)
        lo, hi = bal_inv(P[t] * ge + e, Xc, Xl, C, ge), bal_inv(P[t + 1] * ge + e, Xc, Xl, C, ge)
        dl, c2 = lump_blocks(nme[t], U, m), max(c[t], 2)
        kind = chain_kind(hi - lo, X(lo) - P[t] * ge, c2, dl, ge, C, m.chain_k)
        a_lo = a_hi = -1
        own = lo - 1
        for w in range(lo, hi):
            D = X(w) - P[t] * ge
            a = cut_in_tile(D, c[t], ge, U, th)
            cut[w] = t * U + a
            if kind:
                ac, km, o = chain_cut(D, c2, dl, ge, U, X(w + 1) - X(w), int(w == hi - 1))
                if ncp is not None:
                    km, o = col_cut(D, c2, dl, ge, ncp(nme[t]), km, o, hi - lo == 1)
                cut[w], kinds[w] = t * U + ac, km
                own = w if o else own
            a_lo = a if w == lo else a_lo
            a_hi = a
        wf = lo if a_lo == 0 else lo - 1
        wl = hi - 2 if a_hi == U else hi - 1
        tw.append((own, 1) if kind else (wf, wl - wf + 1))
    return ge, cut, kinds, tw, r0, wok


def bal_pieces(w, ge, cut, kinds, U):
    """chain_pieces with column seams -> [(tile, a, b, mode, wait, k)]: modes 0, 1, 2 as chain_pieces (k = 0), and
    mode 3: the rank in front of a column seam: gate / up of the WHOLE tile, h published, early flag, then the first
            NCP - k column passes of its down projection (the first thing the rank does);
    mode 4: the rank behind it: after the early flag of the rank in front (wait), the last k column passes (the last
            thing it does), into the front rank's slab."""
    u, u1, mL, mR = cut[w], cut[w + 1], kinds[w], kinds[w + 1]
    out = []
    tB = max(u1 - 1, 0) // U
    rp = max(u, tB * U)
    if mR != 0 and rp < u1:
        out.append((tB, rp - tB * U, u1 - tB * U, 3 if mR > COL_K0 else 1, None, max(mR - COL_K0, 0)))
    own = mL == 1 or mL > COL_K0
    x = (max(u - 1, 0) // U + 1) * U if own else u
    m1 = rp if mR != 0 else u1
    while x < m1:
        st = x // U
        b = min(m1, (st + 1) * U) - st * U
        out.append((st, x - st * U, b, 0, None, 0))
        x = st * U + b
    if own:
        tA = (u - 1) // U
        out.append((tA, u - tA * U, U, 4 if mL > COL_K0 else 2, [r for r in range(max(0, w - 255), w) if max(cut[r], tA * U) < min(cut[r + 1], (tA + 1) * U)], max(mL - COL_K0, 0)))
    return out


def check_bal(nme, U, ge, cut, kinds, tw, ncp):
    """check_chain for tables with column seams: every unit once; a tile has its K pieces, or one down projection by
    its owner over the whole tile, or (column seam) the gate / up of all its units by ONE rank, which also runs the
    column passes [0, NCP - k), and the passes [NCP - k, NCP) by the NEXT rank, which waits for exactly that rank and
    does it last; the slab is the front rank's; 1 <= k < NCP."""
    nt = len(nme)
    assert cut[0] == 0 and cut[ge] == nt * U and all(cut[w] <= cut[w + 1] for w in range(ge)) and kinds[0] == 0 and kinds[ge] == 0
    units = [[0] * U for _ in range(nt)]
    kd, own, pub, front, back = [[] for _ in range(nt)], [[] for _ in range(nt)], [[] for _ in range(nt)], [[] for _ in range(nt)], [[] for _ in range(nt)]
    for w in range(ge):
        ps = bal_pieces(w, ge, cut, kinds, U)
        assert sum(b - a for _, a, b, *_ in ps) == cut[w + 1] - cut[w], (w, ps)
        order = [(1, 3, 0, 2, 4).index(p[3]) for p in ps]
        assert order == sorted(order) and sum(p[3] in (1, 3) for p in ps) <= 1 and sum(p[3] in (2, 4) for p in ps) <= 1, (w, ps)
        if ps and ps[0][3] in (1, 3):
            assert all(p[3] == 0 for p in ps[1:-1])
        for t, a, b, md, wt, k in ps:
            assert 0 <= a <= b <= U and (a < b or md in (2, 4)), (w, ps)
            for x in range(a, b):
                units[t][x] += 1
            if md == 1:
                pub[t].append(w)
            elif md == 0:
                kd[t].append((w, a, b))
            elif md == 2:
                own[t].append((w, wt))
            elif md == 3:
                assert (a, b) == (0, U) and 1 <= k < ncp(nme[t]), (w, ps)
                front[t].append((w, k))
            else:
                assert a == b == U and 1 <= k < ncp(nme[t]), (w, ps)
                back[t].append((w, wt, k))
    for t in range(nt):
        assert units[t] == [1] * U, (t, units[t])
        if front[t] or back[t]:
            assert len(front[t]) == 1 and len(back[t]) == 1 and not kd[t] and not own[t] and not pub[t], (t, front[t], back[t])
            (wf, k), (wb, wt, k2) = front[t][0], back[t][0]
            assert wb == wf + 1 and wt == [wf] and k == k2 and tw[t] == (wf, 1), (t, front[t], back[t], tw[t])
        elif own[t]:
            assert len(own[t]) == 1 and not kd[t] and tw[t] == (own[t][0][0], 1) and own[t][0][1] == pub[t] and all(r < own[t][0][0] for r in pub[t]), (t, own[t], pub[t], tw[t])
        else:
            assert not pub[t] and [w for w, _, _ in kd[t]] == list(range(tw[t][0], tw[t][0] + tw[t][1])), (t, kd[t], tw[t], pub[t])
    return True


def bal_work(nme, U, ge, cut, kinds, m, ncp=None):
    """Model work of every rank under a table (cost blocks): its gate / up units and the lumps (column passes) it runs."""
    out = []
    for w in range(ge):
        s = 0.0
        for t, a, b, md, _, k in bal_pieces(w, ge, cut, kinds, U):
            c, d = cost_blocks(nme[t], U, m), lump_blocks(nme[t], U, m)
            if md == 0:
                s += (b - a) * c / U
            else:
                s += (b - a) * (c - d) / U + (d if md == 2 else d * (ncp(nme[t]) - k) / ncp(nme[t]) if md == 3 else d * k / ncp(nme[t]) if md == 4 else 0)
        out.append(s)
    return out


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
    """Target (j / 20) C0 / g -> (ok, Hn, Hd): the piece height is Hn / Hd 16-row blocks (1 <= Hn / Hd <= nm when
    ok); ok: the target is neither below one block nor above a full tile.  nm >= 2."""
    Tn, Td = C0 * k(j), k(20) * g
    ok = (k(cb[1]) * Td <= Tn) & (Tn <= k(cb[nm]) * Td)
    ns, cn, D = k(1), k(cb[1]), k(cb[2] - cb[1])
    for n in range(2, nm):
        hit = k(cb[n]) * Td <= Tn
        ns, cn, D = sel(hit, k(n), ns), sel(hit, k(cb[n]), cn), sel(hit, k(cb[n + 1] - cb[n]), D)
    Hd = D * Td
    return ok, ns * Hd + Tn - cn * Td, Hd


def lock_k(cnt, tiles, ok, Hn, Hd, sel=lambda c, a, b: a if c else b, mx=max, k=int):
    """Pieces of an expert with cnt rows and `tiles` production tiles: round(cnt Hd / (16 Hn)), exactly (32-bit:
    lock_fits); 0: cold (fewer than two pieces, or no lock)."""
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
    inside the window (the first of equals), -1: none.  Exact: rho = 50 CC Kh / (HC (g - Kh)) in 1 / 50 is compared
    as a fraction (wide: 64-bit integers on the device).  win = (lo, aim, hi) in 1 / 50."""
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
    g (a closed form of the call's size: the host op switches the rule off for a call that fails it)."""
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
    expert are in token order; padding rows carry (K << 24) | M and weight 0."""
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
    """A build can take hot_even: its tiles are of near-equal cost whatever their real blocks are, so the grid rule's
    condition `near` (near_equal) holds in every call and the plan kernel decides `aligned` from the tile count alone."""
    c = [cost_blocks(n, U, m) for n in range(1, nm + 1)]
    return nm >= 2 and max(c) * 1024 <= min(c) * m.flat


def hot_shift(BM):
    """S of the division by multiply and shift, r // k = (r inv) >> S with inv = hot_inv(k, S): exact, and r inv below
    2^31, for every 1 <= k <= HOT_KMAX and 0 <= r <= k BM (a test checks every such pair)."""
    return 30 - (BM.bit_length() - 1)


def hot_inv(k, S, kc=int):
    return (kc(1 << S) + k - kc(1)) // k


def hot_div(r, k, inv, S, kc=int):
    """r -> (r // k, r % k) (hot_shift)."""
    q = (r * inv) >> kc(S)
    return q, r - q * k


def hot_quot(c, k, BM, sel=lambda c, a, b: a if c else b, kc=int):
    """c // k for 0 <= c <= k BM (BM a power of two), without a division: the bits of the quotient from the top."""
    q, b = kc(0), BM
    while b:
        q = sel((q + kc(b)) * k <= c, q + kc(b), q)
        b >>= 1
    return q


def hot_aligned(nt, g, auto, U, cus, seam, sel=lambda c, a, b: a if c else b, k=int):
    """The compute kernel's grid rule for a sorter plan of nt tiles of near-equal cost (kernel/compute.py: `al`; host
    mirror: grid_slices): the launch takes the aligned grid.  The kernel's own expressions, its division g // nt
    written as compares (kf >= 2^j: nt 2^j <= g; kf == 3: 3 nt <= g < 4 nt)."""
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
    every tile).  The rows of a tile are in token order; padding rows carry (K << 24) | M and weight 0."""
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
