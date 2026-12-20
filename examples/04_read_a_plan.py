"""This example prints two small plans and shows which workgroup owns which units.

Both plans are printed as one lane per workgroup.  In docs/anim, the figure scripts schedule.py and
cost_line.py use the first plan, and cut.py, grid.py, words.py and reduce.py use the second.  The plans
need no GPU, because zmoe.plan is the kernel's arithmetic on the host.

1. The first plan has six tiles that cost differently.  A tile is one expert and a block of its token rows.
   Only its real 16-row blocks are computed, so a tile with 4 blocks costs more than a tile with 1.  Handing
   out whole tiles in turn leaves one workgroup with 75 cost blocks and another with 32.  The cut by work gives
   every rank 52 to 54.  It lays the tiles on a cost line, takes the ideal cut of every rank and moves it to a
   tile boundary when that is nearer than a seam is worth.  Cost blocks are the planner's unit (a tile of one
   real block is 32), and a tile that is cut counts by its units.

2. The second plan has one token and its eight experts on six workgroups.  The eight tiles cost the same, so
   rank w owns the units [w T // 6, (w + 1) T // 6) of the T = 256 units.  Four tiles are cut and have two
   writers.  Each piece writes its own slab at index tile + rank, and six reducers sum the 12 slabs into the
   224 lines of y.

    python examples/04_read_a_plan.py

Expected output:

    1. Six tiles with 4, 1, 1, 2, 1, 3 real row blocks on four workgroups

    Whole tiles handed out in turn:
      workgroup 0 takes tiles 0 4: 75 cost blocks
      workgroup 1 takes tiles 1 5: 70 cost blocks
      workgroup 2 takes tile 2: 32 cost blocks
      workgroup 3 takes tile 3: 35 cost blocks

    The cut by work:
    6 tiles of 64 rows, 32 units each: 192 units on the work line
    real 16-row blocks 4 1 1 2 1 3; cost blocks 43 32 32 35 32 38
    grid 4, 4 ranks, cut by work: 0 42 96 145 192
    rank  launch id  units       cost   pieces: tile [first unit, end unit) -> slab
       0          0  [  0,  42)  53.0   0 [0, 32) -> 0   1 [0, 10) -> 1
       1          1  [ 42,  96)  54.0   1 [10, 32) -> 2   2 [0, 32) -> 3
       2          2  [ 96, 145)  52.0   3 [0, 32) -> 5   4 [0, 17) -> 6
       3          3  [145, 192)  53.0   4 [17, 32) -> 7   5 [0, 32) -> 8
    2 seams, 8 slabs; tiles with more than one writer: 1 4
    4 reducers (launch ids 0 to 3): 10752 10752 10752 10752 of the 43008 lines of y
    ideal cuts on the cost line: 53.0 106.0 159.0 of 212 cost blocks
    cut 2 is 1.0 cost blocks from the end of tile 2 and moves there

    2. One token and its eight experts on six workgroups

    8 tiles of 16 rows, 32 units each: 256 units on the work line
    grid 6, 6 ranks, equal-unit cut: 0 42 85 128 170 213 256
    rank  launch id  units       pieces: tile [first unit, end unit) -> slab
       0          0  [  0,  42)  0 [0, 32) -> 0   1 [0, 10) -> 1
       1          1  [ 42,  85)  1 [10, 32) -> 2   2 [0, 21) -> 3
       2          2  [ 85, 128)  2 [21, 32) -> 4   3 [0, 32) -> 5
       3          3  [128, 170)  4 [0, 32) -> 7   5 [0, 10) -> 8
       4          4  [170, 213)  5 [10, 32) -> 9   6 [0, 21) -> 10
       5          5  [213, 256)  6 [21, 32) -> 11   7 [0, 32) -> 12
    4 seams, 12 slabs; tiles with more than one writer: 1 2 5 6
    6 reducers (launch ids 0 to 5): 38 38 37 37 37 37 of the 224 lines of y
"""

from zmoe.plan import plan, plan_topk


def ragged_tiles():
    print("1. Six tiles with 4, 1, 1, 2, 1, 3 real row blocks on four workgroups\n")
    rows = [64, 16, 16, 32, 16, 48]  # rows of six experts: one tile each in the 64-row build
    # bm and direct ask for the 64-row build and the plan kernel's cut, which calls above 256 tokens get.
    p = plan(rows, M=192, K=1, g=4, bm=64, direct=False)

    print("Whole tiles handed out in turn:")
    for w in range(4):
        mine = range(w, len(rows), 4)
        tiles = ("tiles " if len(mine) > 1 else "tile ") + " ".join(map(str, mine))
        print(f"  workgroup {w} takes {tiles}: {sum(p.tile_cost[t] for t in mine)} cost blocks")

    print("\nThe cut by work:")
    print(p)
    total = sum(p.tile_cost)
    ideal = [w * total / p.workers for w in range(1, p.workers)]
    print("ideal cuts on the cost line: " + " ".join(f"{x:.1f}" for x in ideal) + f" of {total} cost blocks")
    for w, x in enumerate(ideal, start=1):
        tile = p.cut[w] // p.U - 1  # the tile in front of the cut
        if p.cut[w] % p.U == 0:
            away = sum(p.tile_cost[: tile + 1]) - x
            print(f"cut {w} is {away:.1f} cost blocks from the end of tile {tile} and moves there")


def one_token():
    print("\n2. One token and its eight experts on six workgroups\n")
    ids = [[3, 17, 42, 99, 128, 200, 201, 255]]  # the eight experts of the token, of 256
    print(plan_topk(ids, 256, g=6))


if __name__ == "__main__":
    ragged_tiles()
    one_token()
