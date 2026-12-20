"""These tests run the planner on the host and check the two small plans of the documentation number by
number, and the properties every plan must have (each unit owned once, each slab written once)."""

import contextlib
import io
import pathlib
import random
import runpy

import pytest

from zmoe.kernel import cut as zc
from zmoe.plan import grid_slices, lay, plan, plan_topk, plans_itself, tile_height, xcd_rank

EXAMPLES = pathlib.Path(__file__).resolve().parent.parent / "examples"

# Rows per expert of one call of 576 tokens with real prefill routing, a draw of the point m576real (256 experts,
# 8 per token).
M576_ROWS = [
    61, 66, 0, 0, 8, 13, 0, 0, 8, 2, 0, 0, 1, 0, 24, 22, 1, 1, 66, 61, 0, 0, 0, 0, 1, 1, 0, 0, 33, 39, 77, 69,
    0, 1, 136, 148, 0, 0, 0, 0, 4, 2, 65, 78, 2, 2, 62, 69, 20, 30, 47, 36, 6, 4, 11, 11, 0, 0, 53, 59, 24, 33, 105, 96,
    57, 45, 1, 0, 0, 0, 16, 9, 3, 5, 1, 0, 46, 40, 7, 6, 0, 0, 2, 2, 0, 1, 2, 4, 0, 0, 0, 0, 4, 7, 4, 1,
    0, 0, 0, 0, 5, 9, 1, 3, 63, 75, 6, 7, 0, 0, 0, 0, 11, 3, 0, 0, 9, 17, 1, 0, 18, 19, 2, 2, 0, 0, 4, 0,
    31, 40, 4, 9, 0, 0, 57, 85, 11, 9, 17, 27, 0, 0, 49, 63, 9, 4, 52, 41, 4, 4, 2, 1, 14, 22, 1, 1, 1, 2, 71, 80,
    2, 1, 4, 9, 7, 4, 0, 0, 3, 3, 10, 14, 13, 14, 0, 0, 0, 0, 13, 5, 1, 0, 7, 6, 8, 12, 0, 0, 4, 2, 28, 33,
    49, 48, 1, 1, 0, 0, 72, 90, 17, 15, 0, 0, 136, 127, 58, 54, 0, 0, 1, 1, 0, 0, 86, 63, 1, 0, 0, 0, 0, 0, 10, 10,
    88, 76, 0, 0, 1, 1, 39, 39, 3, 0, 2, 1, 11, 5, 2, 1, 2, 7, 14, 15, 0, 0, 5, 7, 30, 18, 1, 0, 78, 65, 72, 95,
]  # fmt: skip


def one_token(g):
    """One token and its eight experts, which make eight tiles of one row block
    each and 256 units in total."""
    return plan([1] * 8, M=1, K=8, g=g)


def ragged(g):
    """Six tiles of the 64-row build with 4, 1, 1, 2, 1, 3 real row blocks, cut by the plan kernel."""
    return plan([64, 16, 16, 32, 16, 48], M=192, K=1, g=g, bm=64, direct=False)


# ------------------------------------------------------------------------------- one token, eight experts
@pytest.mark.parametrize(
    "g, cut, seams, slabs",
    [
        (3, [0, 85, 170, 256], 2, 10),
        (6, [0, 42, 85, 128, 170, 213, 256], 4, 12),
        (8, list(range(0, 257, 32)), 0, 8),
        (12, [0, 21, 42, 64, 85, 106, 128, 149, 170, 192, 213, 234, 256], 8, 16),
        (256, list(range(257)), 248, 256),
    ],
)
def test_one_token_at_five_grids(g, cut, seams, slabs):
    p = one_token(g)
    assert (p.bm, p.U, p.T, p.direct, p.kind) == (16, 32, 256, True, "equal-unit")
    assert (list(p.cut), p.seams, p.slabs) == (cut, seams, slabs)


def test_one_token_on_six_workgroups():
    p = one_token(6)
    assert [p.pieces(w) for w in range(6)] == [
        [(0, 0, 32), (1, 0, 10)],
        [(1, 10, 32), (2, 0, 21)],
        [(2, 21, 32), (3, 0, 32)],
        [(4, 0, 32), (5, 0, 10)],
        [(5, 10, 32), (6, 0, 21)],
        [(6, 21, 32), (7, 0, 32)],
    ]
    slabs = [[p.slab(t, w) for t, _, _ in p.pieces(w)] for w in range(6)]
    assert slabs == [[0, 1], [2, 3], [4, 5], [7, 8], [9, 10], [11, 12]]  # 6 is free: the cut at 128 is a tile boundary
    assert [t for t in range(8) if p.writers(t)[1] == 2] == [1, 2, 5, 6]
    assert [p.writers(t) for t in range(8)] == [(0, 1), (0, 2), (1, 2), (2, 1), (3, 1), (3, 2), (4, 2), (5, 1)]
    shares = [p.share(r) for r in range(6)]  # 38, 38, 37, 37, 37, 37 of the 224 lines of the token row
    assert p.reducers == 6 and shares == [(0, 38), (38, 76), (76, 113), (113, 150), (150, 187), (187, 224)]


def test_one_token_on_the_kernels_own_grid():
    p = one_token(None)  # 8 tiles on 256 workgroups: 32 slices per tile, one unit each
    assert (p.kind, p.slices, p.workers, p.g) == ("aligned", 32, 256, 256)
    assert all(p.pieces(w) == [(w // 32, w % 32, w % 32 + 1)] for w in range(256))
    assert p.reducers == 224 and p.row_shares and [p.share(r) for r in (0, 223)] == [(0, 1), (223, 224)]


# --------------------------------------------------------------------------------------- six ragged tiles
def test_ragged_tiles_on_the_cost_line():
    p = ragged(4)
    assert p.blocks == (4, 1, 1, 2, 1, 3) and p.tile_cost == (43, 32, 32, 35, 32, 38) and sum(p.tile_cost) == 212
    starts = [sum(p.tile_cost[:t]) for t in range(6)]
    assert starts == [0, 43, 75, 107, 142, 174]
    assert [w * 212 / 4 for w in (1, 2, 3)] == [53.0, 106.0, 159.0]  # the ideal cuts
    m = zc.model(0, 0, 4)
    assert zc.snap_dist(212, 4, zc.snap_k(1, 32, m), m.snap_s) / 4 == 2.0  # blocks a cut moves to reach a boundary


def test_ragged_tiles_on_four_workgroups():
    p = ragged(4)
    assert (p.kind, list(p.cut), p.seams, p.slabs) == ("by work", [0, 42, 96, 145, 192], 2, 8)
    assert p.cut[2] == 3 * 32  # the ideal cut at 106.0 is 1.0 block from the end of tile 2 and moves there
    assert [p.pieces(w) for w in range(4)] == [
        [(0, 0, 32), (1, 0, 10)],
        [(1, 10, 32), (2, 0, 32)],
        [(3, 0, 32), (4, 0, 17)],
        [(4, 17, 32), (5, 0, 32)],
    ]
    assert [p.cost(w) for w in range(4)] == [53.0, 54.0, 52.0, 53.0]
    # whole tiles handed out in turn: workgroup w takes the tiles w and w + 4
    assert [sum(c for t, c in enumerate(p.tile_cost) if t % 4 == w) for w in range(4)] == [75, 70, 32, 35]


def test_ragged_tiles_on_eight_workgroups():
    p = ragged(8)
    assert [w * 212 / 8 for w in (1, 2, 7)] == [26.5, 53.0, 185.5]  # the ideal cuts
    assert list(p.cut) == [0, 19, 42, 68, 96, 119, 145, 169, 192]
    assert p.cut[4] == 3 * 32  # cut 4 moves to the end of tile 2


def test_real_prefill_routing_on_a_grid_of_64():
    p = plan(M576_ROWS, M=576, K=8, g=64)
    assert (p.bm, p.direct, p.even, p.kind, p.workers) == (64, False, False, "by work", 64)
    assert sum(1 for r in M576_ROWS if r) == 179 and max(M576_ROWS) == 148 and len(p.tiles) == 208
    assert [p.blocks.count(n) for n in (1, 2, 3, 4)] == [125, 23, 15, 45]
    assert sum(p.tile_cost) == 7310 and round(7310 / 64, 1) == 114.2  # cost blocks of the call and of one share
    inner = p.cut[1:-1]
    assert (sum(1 for c in inner if c % 32 == 0), sum(1 for c in inner if c % 32)) == (11, 52)
    assert [divmod(c, 32) for c in inner[:6]] == [(2, 28), (6, 14), (9, 27), (13, 0), (16, 9), (19, 11)]


def test_real_prefill_routing_on_the_kernels_own_grid():
    p = plan(M576_ROWS, M=576, K=8)  # 208 tiles: one workgroup each, 48 workgroups own no unit
    assert (p.kind, p.slices, p.workers, p.g, p.seams, p.even) == ("aligned", 1, 208, 256, 0, True)
    mine = [t for t, (e, _) in enumerate(p.tiles) if e == 1]  # expert 1 has 66 rows: 33 + 33; the sorter lays 64 + 2
    assert [p.tiles[t][1] for t in mine] == [33, 33] and [p.blocks[t] for t in mine] == [3, 3]


# ----------------------------------------------------------------------------- the closed forms, one by one
def test_tile_height_of_the_deepseek_v3_shape():
    heights = {M: tile_height(M, 8, 256) for M in (1, 256, 257, 512, 513, 1024, 1025, 4096)}
    assert heights == {1: 16, 256: 16, 257: 32, 512: 32, 513: 64, 1024: 64, 1025: 128, 4096: 128}
    assert tile_height(4096, 8, 256, top=64) == 64  # bf16 weights: no 128-row build


def test_grid_rule_on_256_workgroups():
    slices = [grid_slices(n, 32, 256) for n in range(257)]
    spans = {k: (slices.index(k), 256 - slices[::-1].index(k)) for k in (32, 16, 8, 4, 3, 2, 1)}
    assert spans == {32: (1, 8), 16: (9, 16), 8: (17, 32), 4: (33, 64), 3: (65, 85), 2: (86, 128), 1: (154, 256)}
    # 129 to 153 tiles are too many to cut in two and too few to fill the grid: the rule does not align them
    assert [n for n in range(1, 257) if not slices[n]] == list(range(129, 154))
    assert grid_slices(257, 32, 256) == 0 and grid_slices(0, 32, 256) == 0


def test_decode_calls_on_the_kernels_own_grid():
    def units(tiles, M):
        p = plan([1] * tiles + [0] * (256 - tiles), M=M, K=8)
        return p.kind, p.workers, sorted({p.cut[w + 1] - p.cut[w] for w in range(p.workers)})

    assert units(8, 1) == ("aligned", 256, [1])
    assert units(16, 2) == ("aligned", 256, [2])
    assert units(24, 3) == ("aligned", 192, [4]) and units(32, 4) == ("aligned", 256, [4])
    assert units(75, 16) == ("aligned", 225, [10, 11]) and units(82, 16) == ("aligned", 246, [10, 11])
    assert units(146, 64) == ("equal-unit", 256, [18, 19])
    assert units(246, 256) == ("aligned", 246, [32])
    assert plan([1] * 146 + [0] * 110, M=64, K=8).slabs == 394  # 1.54 pieces per workgroup


def test_4096_balanced_tokens():
    p = plan([128] * 256, M=4096, K=8)  # balanced routing: 256 full tiles of 128 rows
    assert (p.bm, p.kind, p.slices, p.workers, p.seams, p.slabs, p.reducers) == (128, "aligned", 1, 256, 0, 256, 256)
    # bytes of the slabs of one call; stored once and loaded once they are 1,879 MB
    assert sum(4 * rows * p.H for _, rows in p.tiles) == 939_524_096


def test_rank_of_a_launch_id():
    assert [xcd_rank(i, 256) for i in (0, 1, 7, 8, 9, 255)] == [0, 32, 224, 1, 33, 255]  # launch id i runs on XCD i % 8
    for n in (1, 5, 8, 13, 208, 256, 1000):
        assert sorted(xcd_rank(i, n) for i in range(n)) == list(range(n))
        xcd = [i % 8 for i in sorted(range(n), key=lambda i: xcd_rank(i, n))]
        assert xcd == sorted(xcd)  # along the work line the XCDs follow one another


def test_which_calls_plan_themselves():
    direct = [plans_itself(M, 8, 256, tile_height(M, 8, 256)) for M in (1, 16, 17, 256, 257)]
    assert direct == [True, True, True, True, False]
    assert not plans_itself(64, 8, 384, 16) and plans_itself(8, 8, 384, 16)  # above 256 experts: the route plan only


# ------------------------------------------------------------------------------------------ the even layout
def test_even_layout_rows():
    assert lay([66], 64) == [(0, 64), (0, 2)] and lay([66], 64, even=True) == [(0, 33), (0, 33)]
    assert lay([65], 64, even=True) == [(0, 33), (0, 32)]  # a count that straddles a block
    assert lay([0, 5, 64, 129], 64, even=True) == [(1, 5), (2, 64), (3, 43), (3, 43), (3, 43)]
    assert [zc.hot_pos(r, 66, 64) for r in (0, 1, 2, 65)] == [0, 64, 1, 96]  # (r % 2) * 64 + r // 2


@pytest.mark.parametrize("bm", [32, 64])
def test_even_layout_places_every_row_once(bm):
    for n in list(range(1, 4 * bm + 2)) + [700]:
        rows = [0, n, 3]
        p = plan(rows, M=max(n, 300), K=8, bm=bm, direct=False)  # the kernel's own grid: the even layout applies
        assert p.even and lay(rows, bm, even=True) == list(p.tiles)
        seen = {}
        for r in range(n):
            tile, row = p.place(1, r)
            assert p.tiles[tile][0] == 1 and row == seen.get(tile, 0)  # rows of a tile fill in token order
            seen[tile] = row + 1
        assert [seen[t] for t in sorted(seen)] == [rows for e, rows in p.tiles if e == 1]
        assert max(seen.values()) - min(seen.values()) <= 1
        # a grid given by the caller keeps the sorter's layout
        assert not plan(rows, M=max(n, 300), K=8, g=256, bm=bm, direct=False).even


# ----------------------------------------------------------------------- properties of every plan, at random
def random_call(rng):
    E, K = rng.choice([(256, 8), (128, 8), (64, 4), (32, 2), (8, 2)])
    M = rng.choice([1, 2, 5, 16, 17, 64, 200, 256, 257, 400, 576, 1024, 1500, 4096])
    rows = [min(M, int(M * K / E * rng.random() ** rng.choice([0.3, 1, 5]) * 2 + rng.random())) for _ in range(E)]
    g = rng.choice([None, None, 1, 2, 3, 7, 8, 64, 100, 255, 256, 257, 300, 1000])
    return rows, M, K, g, rng.choice([512, 1024, 2048])


def test_every_unit_is_owned_once_and_every_slab_written_once():
    rng = random.Random(0)
    kinds = set()
    for _ in range(1500):
        rows, M, K, g, I = random_call(rng)  # noqa: E741
        p = plan(rows, M, K, g, I=I)
        kinds.add(p.kind)
        assert sum(r for _, r in p.tiles) == sum(rows) and all(0 < r <= p.bm for _, r in p.tiles)
        assert p.workers <= p.g and (g is not None or p.g == 256)
        pieces = [(w, t, a, b) for w in range(p.workers) for t, a, b in p.pieces(w)]
        owned = [t * p.U + u for _, t, a, b in pieces for u in range(a, b)]
        assert owned == list(range(p.T))  # each unit once, in the order of the work line
        slabs = [p.slab(t, w) for w, t, _, _ in pieces]
        assert len(set(slabs)) == len(slabs) == p.slabs and p.seams == len({c for c in p.cut[1:-1] if c % p.U})
        for t in range(len(p.tiles)):
            first, n = p.writers(t)
            assert [w for w, tile, _, _ in pieces if tile == t] == list(range(first, first + n))
        cut_tiles = sum(1 for t in range(len(p.tiles)) if p.writers(t)[1] > 1)
        assert cut_tiles <= max(p.workers - 1, 0)  # at most g - 1 tiles are cut, whatever the size of the call
        ids = sorted(p.launch_id(w) for w in range(p.workers))
        assert ids == list(range(p.workers)) and all(xcd_rank(p.launch_id(w), p.workers) == w for w in range(p.workers))
        assert p.schedule()[p.launch_id(0)] == (0, p.pieces(0)) and all(ps == [] for _, ps in p.schedule()[p.workers :])
    assert kinds == {"aligned", "equal-unit", "by work"}


def test_the_reducers_share_every_line_once():
    rng = random.Random(1)
    row_shares = 0
    for _ in range(1500):
        rows, M, K, g, I = random_call(rng)  # noqa: E741
        H = rng.choice([64, 1024, 7168])
        p = plan(rows, M, K, g, I=I, H=H)
        lines, R = M * H // 32, p.reducers
        assert R == max(1, min(p.g, 256, lines))
        spans = [p.share(r) for r in range(R)]
        assert spans[0][0] == 0 and spans[-1][1] == lines and all(a[1] == b[0] for a, b in zip(spans, spans[1:]))
        assert all(a < b for a, b in spans)
        if p.row_shares:  # every share lies inside one token row
            row_shares += 1
            assert all(a // (H // 32) == (b - 1) // (H // 32) for a, b in spans)
    assert row_shares > 50


def test_plan_from_topk_ids():
    rng = random.Random(2)
    ids = [rng.sample(range(32), 4) for _ in range(40)]
    rows = [sum(e in token for token in ids) for e in range(32)]
    assert plan_topk(ids, 32, 7, I=256) == plan(rows, 40, 4, 7, I=256)
    ids[0][0] = -1  # a route to no expert
    assert sum(r for _, r in plan_topk(ids, 32, 7, I=256).tiles) == 159


def test_example_04_prints_its_docstring():
    path = EXAMPLES / "04_read_a_plan.py"
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        doc = runpy.run_path(str(path), run_name="__main__")["__doc__"]
    expected = [line[4:] for line in doc.split("Expected output:\n\n")[1].rstrip().split("\n")]
    assert out.getvalue().rstrip().split("\n") == expected
