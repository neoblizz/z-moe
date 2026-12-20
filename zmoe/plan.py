"""This module computes the plan of a call on the host with the kernel's own arithmetic.

A call routes each of M tokens to K of E experts.  The kernel sorts the routes by expert and works on tiles.
A tile is one expert and a block of up to `bm` of its token rows.  A unit is 64 neurons of one tile, so a
tile has U = I / 64 units.  The work line is the units of all tiles in tile order, and it has T = tiles x U
units.  A grid of g workgroups cuts the work line into contiguous ranges, one per rank (a rank is a
workgroup's position on the line).  The units of one tile that one rank owns are a piece.  Every piece writes
a slab, its private partial output, at index tile + rank.  The last workgroups of the grid are the reducers,
which sum the slabs into y.

A call gets one of three cuts (docs/02-the-idea.md walks through them):

  aligned      Only where the kernel chooses the grid itself (g=None, 256 workgroups).  Every tile is cut into
               k equal slices and each slice is one workgroup, so no workgroup crosses a tile boundary.  The
               test is grid_slices(), with the fitted constant SEAM = 24.
  equal-unit   Rank w owns the units [w T // n, (w + 1) T // n) on n = min(g, T) ranks.
  by work      Only sorter-plan calls whose tiles differ in real 16-row blocks.  The tiles lie on a cost line,
               and the ideal cut of a rank moves to a tile boundary when that is nearer than a seam is worth
               (zmoe.kernel.cut.cut_table with the production cost model).

This module needs no GPU and no FlyDSL.  zmoe.kernel.cut is integer arithmetic that the kernel shares with the
host, and the closed forms below are those of the kernel (zmoe/kernel/zmoe.py, config.py and op.py).
tests/test_plan_on_device.py compares the two on the device.  The module plans the default build without an
expert mask.  The fast variant cuts some calls of 16-row and 64-row tiles another way (docs/03-the-kernel.md),
which is not planned here.

    >>> from zmoe.plan import plan
    >>> p = plan([1] * 8, M=1, K=8, g=6)       # one token and its eight experts on six workgroups
    >>> p.cut, p.seams, p.slabs
    ((0, 42, 85, 128, 170, 213, 256), 4, 12)
    >>> p.pieces(1)                            # (tile, first unit, end unit)
    [(1, 10, 32), (2, 0, 21)]

print(p) shows the plan as one lane per workgroup, and examples/04_read_a_plan.py reads two plans that way.
"""

from __future__ import annotations

from bisect import bisect_left, bisect_right
from dataclasses import dataclass
from functools import cached_property

from zmoe.kernel import cut as zc

NEURONS = 64  # neurons of a unit
CUS, XCDS = 256, 8  # compute units of an MI355X and its dies (XCDs)
SEAM = 24  # the grid rule's constant: the price of crossing a tile boundary, in tile-times


def tile_height(M, K, E, top=128, cus=CUS):
    """The tile height in rows is the smallest power of two >= 2 M K / max(E, cus), limited to [16, top].

    When there are at least as many experts as compute units, that is twice the mean number of rows of
    an expert, so under near-uniform routing every expert still fits in one tile unless top limits the
    height.  With fewer experts it is twice the mean number of rows per compute unit.  top is the tallest
    tile a build has, which is 128 rows with MXFP4 weights and 64 with bf16 weights."""
    bm, d = 16, max(E, cus)
    while bm < top and bm * d < 2 * M * K:
        bm *= 2
    return bm


def plans_itself(M, K, E, bm):
    """True where the compute kernel plans the call by itself from the top-k ids (the direct plan, one launch).

    There are two direct plans.  The route plan takes up to 16 tokens and 256 routes.  The token plan takes
    up to 256 tokens, 256 experts and 8 experts per token.  In these plans a route, a token or an expert
    occupies one of the 256 threads of a workgroup.  Any other call has its rows sorted and its cut written
    by a plan kernel first (the sorter plan, two launches)."""
    route = bm == 16 and M <= 16 and M * K <= 256 and E <= 1024
    token = bm <= 64 and M <= 256 and E <= 256 and K <= 8
    return route or token


def grid_slices(tiles, U, g, cus=CUS, seam=SEAM):
    """The grid rule gives the number k of equal slices of every tile, or 0 where the grid is not aligned.

    k is the largest power of two that both g // tiles and U hold (3 where g // tiles is 3 and U >= 3), and
    tiles x k workgroups work.  The rule prices the workgroups without work against the cuts inside a tile
    (338 and 662 are fitted constants, and a cut inside a tile costs `seam` tile-times).  It aligns iff
    0 < tiles <= g and
    tiles (cus - tiles k) 338 < seam (662 cus + 338 tiles k)."""
    room, k = g // max(tiles, 1), 1
    for j in range(1, U.bit_length()):
        if room >= 1 << j:
            k = 1 << j
    if U >= 3 and room == 3:
        k = 3
    pays = tiles * (cus - tiles * k) * 338 < seam * (662 * cus + 338 * tiles * k)
    return k if 0 < tiles <= g and pays else 0


def xcd_rank(i, n, xcds=XCDS):
    """Launch id i of n working workgroups -> its rank.

    Launch ids go to the XCDs round-robin, with launch id i on XCD i % 8.  The ranks of one XCD are
    consecutive, so two neighbors on the work line usually sit on one XCD and share its cache."""
    x = i % xcds
    return x * (n // xcds) + min(x, n % xcds) + i // xcds


def lay(rows, bm, even=False):
    """Rows per expert -> (expert, rows) of every tile, in expert order.

    An expert with r rows has ceil(r / bm) tiles, which are full tiles and a rest.  If even is true, its
    rows are dealt evenly over those tiles (66 rows are 33 + 33, where the sorter lays 64 + 2), so that
    the tiles sweep in step."""
    return [(e, r) for e, n in enumerate(rows) if n > 0 for r in zc.hot_rows(n, bm, even)]


@dataclass(frozen=True)
class Plan:
    """The plan of one call, made by plan() and plan_topk().  print() shows one lane per workgroup."""

    tiles: tuple  # (expert, rows) of every tile, in the order of the work line
    bm: int  # tile height: rows of a full tile
    U: int  # units of a tile
    g: int  # workgroups launched
    cut: tuple  # rank w owns the units [cut[w], cut[w + 1]) of the work line
    kind: str  # "aligned", "equal-unit" or "by work"
    slices: int  # aligned: slices of a tile; else 0
    M: int  # tokens of the call
    H: int  # hidden width: a token row of y is H / 32 lines of 64 bytes
    direct: bool  # the compute kernel planned by itself; else a plan kernel ran first
    even: bool  # an expert with more rows than one tile has them dealt evenly over its tiles

    @property
    def T(self):
        """Units on the work line."""
        return len(self.tiles) * self.U

    @property
    def workers(self):
        """Ranks of the cut, held by the first `workers` launch ids.  The other workgroups own no unit."""
        return len(self.cut) - 1

    @property
    def blocks(self):
        """Real 16-row blocks of every tile.  The kernel computes only these."""
        return tuple((rows + 15) // 16 for _, rows in self.tiles)

    @cached_property
    def tile_cost(self):
        """Cost of every tile in the planner's cost blocks (32 if it has one real block)."""
        m = zc.model(self.H, 0, self.bm // 16)
        return tuple(zc.cost_blocks(n, self.U, m) for n in self.blocks)

    @cached_property
    def _ids(self):
        ids = [0] * self.workers
        for i in range(self.workers):
            ids[xcd_rank(i, self.workers)] = i
        return ids

    def launch_id(self, w):
        """The launch id of rank w (xcd_rank() is the other direction)."""
        return self._ids[w]

    def pieces(self, w):
        """The pieces of rank w as (tile, first unit, end unit), in the order the workgroup computes them."""
        u, end, out = self.cut[w], self.cut[w + 1], []
        while u < end:
            tile = u // self.U
            stop = min(end, (tile + 1) * self.U)
            out.append((tile, u - tile * self.U, stop - tile * self.U))
            u = stop
        return out

    def schedule(self):
        """(rank, pieces) per launch id.  A workgroup without work is (launch id, [])."""
        ranks = [xcd_rank(i, self.workers) for i in range(self.workers)]
        return [(w, self.pieces(w)) for w in ranks] + [(i, []) for i in range(self.workers, self.g)]

    def slab(self, tile, w):
        """Index of the slab that rank w writes for its piece of the tile.  No two pieces share one."""
        return tile + w

    def writers(self, tile):
        """(first rank, ranks) that own units of the tile.  A reducer reads the slabs tile + rank of all of them."""
        first = bisect_right(self.cut, tile * self.U) - 1
        return first, bisect_left(self.cut, (tile + 1) * self.U) - first

    @cached_property
    def slabs(self):
        """Slabs the call writes, one per piece."""
        return sum(len(self.pieces(w)) for w in range(self.workers))

    @property
    def seams(self):
        """Cuts inside a tile.  Each costs one more slab and one more set of down passes."""
        return self.slabs - len(self.tiles)

    def cost(self, w):
        """Work of rank w in cost blocks.  A cut tile counts by its units."""
        return sum(self.tile_cost[t] * (b - a) for t, a, b in self.pieces(w)) / self.U

    @cached_property
    def _experts(self):
        out = {}
        for t, (e, rows) in enumerate(self.tiles):
            first, n = out.get(e, (t, 0))
            out[e] = (first, n + rows)
        return out

    def place(self, expert, r):
        """Row r of an expert, counted in token order -> (tile, row of the tile).

        The sorter fills an expert's tiles one after the other.  The even layout puts row r of an expert with k
        tiles into its tile r % k at row r // k."""
        first, n = self._experts[expert]
        pos = zc.hot_pos(r, n, self.bm, self.even)
        return first + pos // self.bm, pos % self.bm

    @property
    def reducers(self):
        """Reducers of the call, the last min(g, 256, lines of y) launch ids.  That is at most one per compute
        unit and one per 64-byte line of y."""
        return max(1, min(self.g, CUS, self.M * (self.H // 32)))

    @cached_property
    def row_shares(self):
        """True where the reducers of a token row divide that row among themselves.  Otherwise all reducers
        take an equal share of all lines.  The kernel takes row shares only where they cannot change a bit of
        y, that is, where there are at least as many reducers as token rows, the largest share has n <= 16
        lines, a tile can have at most 32 // n writers, and the call has no cut table."""
        R, M, L, T = self.reducers, max(self.M, 1), self.H // 32, max(self.T, 1)
        most = max((M * L + R - 1) // R, (L + R // M - 1) // max(R // M, 1))  # lines of the largest share, either way
        writers = self.slices or (self.U * self.workers + T - 1) // T + 1  # writers of a tile, at most
        table = not self.direct and self.kind != "aligned"
        return M <= R and most <= 16 and 32 // most >= writers and not table

    def share(self, rho):
        """Reducer rho (launch id g - reducers + rho) -> the lines [first, end) of y that it sums.

        A line is 64 bytes of y, 32 bf16 values.  Token row t is the lines [t H / 32, (t + 1) H / 32)."""
        R, M, L = self.reducers, max(self.M, 1), self.H // 32
        if not self.row_shares:
            d, r = divmod(self.M * L, R)
            first = rho * d + min(rho, r)
            return first, first + d + (rho < r)
        t = ((rho + 1) * M + R - 1) // R - 1  # token row t belongs to the reducers [t R // M, (t + 1) R // M)
        r0 = t * R // M
        d, r = divmod(L, max((t + 1) * R // M - r0, 1))
        first = t * L + (rho - r0) * d + min(rho - r0, r)
        return first, first + d + (rho - r0 < r)

    def __str__(self):
        n, R, ranks, width = len(self.tiles), self.reducers, self.workers, len(str(self.T))
        ragged = len(set(self.blocks)) > 1  # tiles that cost differently: show the cost of every tile and rank
        out = [f"{n} tiles of {self.bm} rows, {self.U} units each: {self.T} units on the work line"]
        if ragged:
            out.append(f"real 16-row blocks {_join(self.blocks)}; cost blocks {_join(self.tile_cost)}")
        how = "cut by work" if self.kind == "by work" else "equal-unit cut"
        if self.slices:
            how = f"aligned, {self.slices} slice{'s' * (self.slices > 1)} per tile"
        cut = f": {_join(self.cut)}" if ranks <= 16 else ""  # a longer cut is in the lanes below
        out.append(f"grid {self.g}, {ranks} rank{'s' * (ranks != 1)}, {how}{cut}")
        head = "rank  launch id  " + "units".ljust(2 * width + 6) + ("cost   " if ragged else "")
        out.append(head + "pieces: tile [first unit, end unit) -> slab")
        for w in range(ranks):
            pieces = "   ".join(f"{t} [{a}, {b}) -> {self.slab(t, w)}" for t, a, b in self.pieces(w))
            units = f"[{self.cut[w]:{width}}, {self.cut[w + 1]:{width}})"
            cost = f"{self.cost(w):<7.1f}" if ragged else ""
            out.append(f"{w:4}  {self.launch_id(w):9}  {units}  {cost}{pieces}")
        cut_tiles = [t for t in range(n) if self.writers(t)[1] > 1]
        more = f"; tiles with more than one writer: {_join(cut_tiles)}" if cut_tiles else ""
        out.append(f"{self.seams} seams, {self.slabs} slabs{more}")
        sizes = [end - first for first, end in map(self.share, range(R))]
        each = f"{min(sizes)} to {max(sizes)} each" if min(sizes) < max(sizes) else f"{sizes[0]} each"
        each = _join(sizes) if R <= 8 else each
        who = f"launch id {self.g - 1}" if R == 1 else f"launch ids {self.g - R} to {self.g - 1}"
        out.append(f"{R} reducer{'s' * (R != 1)} ({who}): {each} of the {self.M * (self.H // 32)} lines of y")
        return "\n".join(out)

def _join(numbers):
    return " ".join(map(str, numbers))

def plan(rows, M, K, g=None, *, I=2048, H=7168, bm=None, direct=None, top=128):  # noqa: E741
    """The plan of a call from the rows of every expert.

    rows[e] is the number of tokens routed to expert e, M the tokens of the call and K the experts per token.
    g is the grid.  None launches one workgroup per compute unit (256) and lets the grid rule choose how many
    of them work.  A number launches that many, and all of them work while there are units for them.  I and H
    are the layer's intermediate and hidden widths (the defaults are those of DeepSeek-V3).

    Two keywords override choices of the kernel.  bm is the tile height (default tile_height(M, K, E, top)).
    direct says whether the compute kernel plans by itself (default plans_itself(M, K, E, bm), the kernel's
    rule for the builds of the default tile heights)."""
    E, grid = len(rows), CUS if g is None else g
    bm = tile_height(M, K, E, top) if bm is None else bm
    U, nm = I // NEURONS, bm // 16
    model = zc.model(H, 0, nm)  # the production cost model of a build with nm row blocks per tile
    direct = plans_itself(M, K, E, bm) if direct is None else direct
    n = sum(-(-r // bm) for r in rows)  # tiles: ceil(r / bm) per expert
    T = n * U
    k = grid_slices(n, U, grid) if g is None else 0
    # The even layout: sorter-plan calls on an aligned grid, in the builds whose tiles cost about the same
    # whatever their real blocks are (32 and 64 rows), inside the limits of the plan kernel.
    fits = E <= CUS and M <= 32768 and M * K // bm + min(E, M * K) <= 4096
    even = bool(k) and not direct and fits and zc.hot_ok(nm, U, model)
    tiles = lay(rows, bm, even)
    blocks = [(r + 15) // 16 for _, r in tiles]
    if k and (direct or zc.tiles_near_equal(blocks, U, model)):
        cut, kind = [(w // k) * U + (w % k) * U // k for w in range(n * k)] + [T], "aligned"
    elif direct:
        ranks = max(1, min(grid, T))
        cut, kind = [w * T // ranks for w in range(ranks + 1)], "equal-unit"
    else:  # the plan kernel's cut table; tiles of one cost give the equal-unit cut
        ranks, cut, _ = zc.cut_table(blocks, U, grid, model)
        kind = "equal-unit" if cut == [w * T // ranks for w in range(ranks + 1)] else "by work"
    return Plan(tuple(tiles), bm, U, grid, tuple(cut), kind, k if kind == "aligned" else 0, M, H, direct, even)


def plan_topk(topk_ids, E, g=None, **kw):
    """The plan of a call from its top-k ids [M, K] (a tensor or nested lists) for a layer of E experts.

    Ids outside [0, E) get no row, as in the kernel.  The K ids of a token are distinct.  A token that names
    an expert twice is a case the kernel computes a second time, and this module does not plan it."""
    ids = topk_ids.tolist() if hasattr(topk_ids, "tolist") else topk_ids
    rows = [0] * E
    for token in ids:
        for e in token:
            if 0 <= e < E:
                rows[e] += 1
    return plan(rows, len(ids), len(ids[0]) if ids else 0, g, **kw)
