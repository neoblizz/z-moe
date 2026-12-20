"""This script draws cost-line.png, which shows six unequal tiles on the cost line, the ideal cuts, the cuts
taken and the cut that snaps.

    PYTHONPATH=. python3 docs/anim/cost_line.py [--review DIR]

Every number in the figure comes from data(), which asks the planner.  check() recomputes them from the
planner's own functions in zmoe.kernel.cut and stops the script on a difference.
"""

import os
import re
import sys

import engine
import schedule  # the pilot drawing: the same six tiles, the same line at the same scale
import style
from engine import Canvas
from zmoe.kernel import cut as zc
from zmoe.plan import plan

ROWS, G = schedule.ROWS, schedule.G  # token rows of six experts, one tile each in the 64-row build; four workgroups
WINDOW = (96, 117)  # the part of the cost line that the lower strip shows ten times wider

TITLE = "Cuts on the cost line"
NAMES = ["six tiles of {} and {} cost blocks on the cost line", "the same line from {} to {} at ten times the scale"]
KEY = [("ideal", "ideal cut"), ("taken", "cut taken"), ("bracket", "snap distance around a tile boundary")]  # (mark, what it is)
PROVENANCE = ("Six tiles with 4, 1, 1, 2, 1 and 3 row blocks on four workgroups. "
              "Costs are computed by the planner and are not measured.")


def data():
    d = schedule.data()  # blocks, cost, start, total, shares, ideal, cuts: the plan in cost blocks
    p = plan(ROWS, M=sum(ROWS), K=1, g=G, bm=64, direct=False)
    m = zc.model(p.H, 0, p.bm // 16)
    ge = p.workers
    # How far a cut is moved to a boundary of tile t, in cost blocks (the planner counts in 1 / ge blocks).
    d["snap"] = [zc.snap_dist(d["total"], ge, zc.snap_k(n, p.U, m), m.snap_s) / ge for n in p.blocks]
    d["moved"] = [w for w in range(1, ge) if d["cuts"][w - 1] != d["ideal"][w - 1]]
    w = d["moved"][0]
    left = d["start"].index(d["cuts"][w - 1]) - 1  # the tile that ends where the cut went
    d["left"] = left
    d["ideal_name"] = f"ideal cut {w} at {num(d['ideal'][w - 1])}"
    d["taken_name"] = f"taken at {num(d['cuts'][w - 1])}, the end of tile {left}"
    d["snap_name"] = "snap distance (from the tile's fixed cost)"
    d["line_name"] = NAMES[0].format(", ".join(map(str, d["cost"][:-1])), d["cost"][-1])
    d["window_name"] = NAMES[1].format(*WINDOW)
    return d


def num(v):
    return str(int(v)) if float(v).is_integer() else f"{v:.1f}"


def numbers(s):
    return [float(v) for v in re.findall(r"\d+(?:\.\d+)?", s)]


def same(what, got, want):
    if got != want:
        sys.exit(f"FAIL {what}: the figure has {got!r}, the planner gives {want!r}")
    print(f"ok   {what}: {want if len(str(want)) < 90 else str(want)[:86] + ' ...'}")


def check(d):
    """Recompute every number the figure shows, without zmoe.plan, and then compare every string drawn."""
    U, nm = 32, 4  # a tile is 32 units and, in the 64-row build, 4 row blocks
    blocks = [-(-rows // 16) for rows in ROWS]
    m = zc.model(7168, 0, nm)
    ge, cut, tw = zc.cut_table(blocks, U, G, m)
    zc.check_table(blocks, U, ge, cut, tw)
    cost = [zc.cost_blocks(n, U, m) for n in blocks]
    start = [sum(cost[:t]) for t in range(len(cost))]
    total = sum(cost)

    def at(unit):  # a unit of the work line -> its place on the cost line; a cut tile counts by its units
        return start[unit // U] + cost[unit // U] * (unit % U) / U if unit < len(cost) * U else total

    ideal = [w * total / ge for w in range(1, ge)]
    cuts = [at(cut[w]) for w in range(1, ge)]
    one = m.f(1) + U * m.v(1)  # a whole tile of one real block, which is 32 cost blocks
    snap = [int(1.5 * 32 * m.f(n) / one * ge) / ge for n in blocks]  # 1.5 fixed costs of a piece, in 1 / ge blocks
    same("cost blocks of the tiles", d["cost"], cost)
    same("tile starts on the cost line", d["start"], start)
    same("ideal cuts", d["ideal"], ideal)
    same("cuts on the cost line", d["cuts"], cuts)
    same("snap distance of every tile", d["snap"], snap)
    moved = []
    for w, (x, y) in enumerate(zip(ideal, cuts), start=1):
        t = max(i for i in range(len(cost)) if start[i] <= x)  # the tile of the ideal cut
        near = x - start[t] < snap[t] or start[t] + cost[t] - x <= snap[t]
        assert near == (x != y) and (not near or y in start), (w, x, y)
        moved += [w] * near
    same("cuts that moved", d["moved"], moved)
    w = moved[0]
    left = start.index(cuts[w - 1]) - 1
    same("name of the line", d["line_name"], f"six tiles of {', '.join(map(str, cost[:-1]))} and {cost[-1]} cost blocks on the cost line")
    same("names", (d["ideal_name"], d["taken_name"]),
         (f"ideal cut {w} at {num(ideal[w - 1])}", f"taken at {num(cuts[w - 1])}, the end of tile {left}"))
    same("cuts taken at their ideal place, the cut that moved, the tile that ends there", ([1, 3], 2, 2),
         ([v for v in range(1, ge) if v not in moved], w, left))
    same("provenance", PROVENANCE, f"Six tiles with {', '.join(map(str, blocks[:-1]))} and {blocks[-1]} row blocks on four workgroups. "
         "Costs are computed by the planner and are not measured.")
    assert (len(cost), ge) == (6, 4) and WINDOW[0] < ideal[w - 1] < cuts[w - 1] < WINDOW[1]
    allowed = set(range(len(cost))) | set(cost) | set(ideal) | set(cuts) | set(start) | {total} | set(snap) | set(range(WINDOW[0], WINDOW[1] + 1))
    drawn, text = [], engine.Canvas.text

    def recording(self, x, y, s, *a, **k):
        drawn.append(s)
        return text(self, x, y, s, *a, **k)

    engine.Canvas.text = recording
    try:
        figure(d)
    finally:
        engine.Canvas.text = text
    seen = {v for s in drawn for v in numbers(s)}
    same("numbers in the figure that the planner does not give", sorted(seen - allowed), [])


# Layout, shown px.  The upper line is that of schedule.py: one cost block is 3 px.  The lower one is ten times wider.
H = 384
M = style.MARGIN
PXB, LINE_X, LINE_Y, LANE_H = schedule.PXB, schedule.LINE_X, schedule.LINE_Y, schedule.LANE_H
ZOOM = 10
Z_Y = 221
KEY_BRACKET, KEY_GAP = 24, 24  # the key: the length of its bracket; surface between two entries


def bracket(c, x0, x1, y):
    """A rule from x0 to x1 under a bar, with short ends toward it."""
    c.hrule(x0, y, x1 - x0, "ink")
    for x in (x0, x1 - 1):
        c.vrule(x, y - 3, 4, "ink")


def strip(c, d, x_of, y, scale, lo, hi, named):
    """Draw the cost line from lo to hi with its hairlines, marks and brackets.

    named: a tile part has its name inside."""
    for lane in d["shares"]:
        for tile, c0, length in lane:
            a, b = max(c0, lo), min(c0 + length, hi)
            if b > a:
                c.rect(x_of(a), y, scale * (b - a) - 1, LANE_H, schedule.shade(tile))
                name = f"tile {tile}" if named else str(tile)
                c.text(x_of(a) + (scale * (b - a) - 1) / 2, y + LANE_H / 2 - 1, name, "label", "medium", "ink", "mm")
    for t in range(1, len(d["start"])):  # how far a cut is moved to this boundary, from either side
        a, b = d["start"][t] - d["snap"][t - 1], d["start"][t] + d["snap"][t]
        if lo <= a and b <= hi:
            bracket(c, x_of(a), x_of(b), y + LANE_H + 10)
    for x in d["ideal"]:
        if lo <= x <= hi:
            c.vrule(x_of(x) - 0.5, y - 6, LANE_H + 20, "ink 2")  # longer than a mark: it shows under one
    for x in d["cuts"]:
        if lo <= x <= hi:
            c.vrule(x_of(x) - 1, y - 6, LANE_H + 12, "ink", style.MARK)


def figure(d):
    c = Canvas(H)
    c.text(M, 34, TITLE, "title", "semibold")

    # The whole line: tile starts on the axis, the cuts over the tiles.
    def x1(v):
        return LINE_X + PXB * v

    c.text(M, 62, d["line_name"], "label", "medium")
    strip(c, d, x1, LINE_Y, PXB, 0, d["total"], named=False)
    for x, y in zip(d["ideal"], d["cuts"]):
        if x == y:
            c.text(x1(y), LINE_Y - 11, num(y), "label", "mono", "ink", "ms")
        else:
            c.text(x1(x) - 4, LINE_Y - 11, num(x), "label", "mono", "ink 2", "rs")
            c.text(x1(y) + 4, LINE_Y - 11, num(y), "label", "mono", "ink", "ls")
    ya = LINE_Y + LANE_H + 18
    c.hrule(LINE_X, ya, PXB * d["total"])
    for v in d["start"] + [d["total"]]:
        c.vrule(x1(v) - (1 if v == d["total"] else 0), ya, 5)
        c.text(x1(v), ya + 18, num(v), "label", "regular", "ink 2", "ms")

    # The part around the cut that moved, ten times wider.
    lo, hi = WINDOW
    w = d["moved"][0]
    x, y, t = d["ideal"][w - 1], d["cuts"][w - 1], d["left"]

    def x2(v):
        return LINE_X + ZOOM * PXB * (v - lo)

    c.text(M, Z_Y - 38, d["window_name"], "label", "medium")
    strip(c, d, x2, Z_Y, ZOOM * PXB, lo, hi, named=True)
    c.text(x2(x) - 7, Z_Y - 11, d["ideal_name"], "label", "regular", "ink 2", "rs")
    c.text(x2(y) + 7, Z_Y - 11, d["taken_name"], "label", "regular", "ink", "ls")
    yb = Z_Y + LANE_H + 28
    for a, b, s in ((y - d["snap"][t], y, d["snap"][t]), (y, y + d["snap"][t + 1], d["snap"][t + 1])):
        c.text(x2((a + b) / 2), yb, f"{s:.1f}", "label", "mono", "ink", "ms")
    c.vrule(x2(y) - 0.5, Z_Y + LANE_H + 10, 4, "ink")
    assert x2(y - d["snap"][t]) - 10 - c.text_width(d["snap_name"]) >= M, "the name of the snap distance leaves the panel"
    c.text(x2(y - d["snap"][t]) - 10, yb, d["snap_name"], "label", "regular", "ink 2", "rs")
    ya = Z_Y + LANE_H + 40
    c.hrule(LINE_X, ya, ZOOM * PXB * (hi - lo))
    for v in range(lo, hi + 1):
        c.vrule(x2(v) - (1 if v == hi else 0), ya, 5)
        if v % 5 == 0 or v in (lo, hi):
            c.text(x2(v), ya + 18, num(v), "label", "regular", "ink 2", "ms")

    kx, ky = M, H - 44  # the key, in one line: a mark, then what it is
    for mark, words in KEY:
        if mark == "ideal":
            c.vrule(kx, ky - 11, 13, "ink 2")
            kx += style.RULE + 6
        elif mark == "taken":
            c.vrule(kx, ky - 11, 13, "ink", style.MARK)
            kx += style.MARK + 6
        else:
            assert mark == "bracket", mark
            bracket(c, kx, kx + KEY_BRACKET, ky - 4)
            kx += KEY_BRACKET + 6
        c.text(kx, ky, words, "label", "regular", "ink 2")
        kx += c.text_width(words) + KEY_GAP
    assert kx - KEY_GAP <= style.WIDTH - M, "the key is longer than the panel"
    assert c.text_width(PROVENANCE, "provenance") <= style.WIDTH - 2 * M, "the provenance line is too long"
    c.text(M, H - 22, PROVENANCE, "provenance", "regular", "ink 2")
    return c


if __name__ == "__main__":
    review = sys.argv[sys.argv.index("--review") + 1] if "--review" in sys.argv else None
    d = data()
    check(d)
    im = engine.quantize(figure(d).im).convert("RGB")
    out = os.path.normpath(os.path.join(style.HERE, "..", "fig", "cost-line.png"))
    im.save(out, optimize=True)
    print(f"{out}: {os.path.getsize(out)} bytes, {im.size[0]} x {im.size[1]} px")
    if review:
        im.save(os.path.join(review, "cost-line.png"))
