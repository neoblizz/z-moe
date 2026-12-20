"""This script draws words.png, which shows tile, unit, piece, slab and reducer, each pointed out once on the plan
of one token on six workgroups.

    PYTHONPATH=. python3 docs/anim/words.py [--review DIR]

Every number in the figure comes from data(), which asks the planner.  check() recomputes them from the
planner's own functions in zmoe.kernel.cut and stops the script on a difference.
"""

import os
import re
import sys

import cut as line  # the pilot drawing: the same call and the same line
import engine
import style
from engine import Canvas
from zmoe import plan as zp
from zmoe.kernel import cut as zc

IDS, EXPERTS, G = line.IDS, line.EXPERTS, line.G  # one token and its eight experts, of 256, on six workgroups
TILE, RANK = 1, 1  # the tile that is pointed at, and the rank whose piece of it is
UNIT = 164  # the unit that is pointed at
REDUCER = 3

TITLE = "Tile, unit, piece, slab and reducer in the plan of a one-token call"
PROVENANCE = "The planner's plan for one token with eight experts on six workgroups, computed on the host."
I = 2048  # noqa: E741  the layer's intermediate width (DeepSeek-V3)


def data():
    p = zp.plan_topk(IDS, EXPERTS, g=G, I=I)
    lines = p.M * (p.H // 32)
    a, b = next((a, b) for t, a, b in p.pieces(RANK) if t == TILE)
    used = sorted(p.slab(t, w) for w in range(p.workers) for t, _, _ in p.pieces(w))
    return {
        "tiles": len(p.tiles),
        "U": p.U,
        "T": p.T,
        "g": p.workers,
        "cut": list(p.cut),
        "owner": [w for w in range(p.workers) for _ in range(p.cut[w], p.cut[w + 1])],
        "piece": (p.U * TILE + a, p.U * TILE + b),  # on the work line
        "slab": p.slab(TILE, RANK),
        "cells": max(used) + 1,
        "unused": [i for i in range(max(used) + 1) if i not in used],
        "shares": [p.share(rho) for rho in range(p.reducers)],
        "words": [
            ("tile", "one expert and one block of its rows"),
            ("unit", f"{I // p.U} neurons of one tile"),
            ("piece", "the units of one tile that one workgroup owns"),
            ("slab", "the private partial output of a piece"),
            ("reducer", "a workgroup that sums slabs into y at its end"),
        ],
        "line_name": "work line",
        "slab_name": f"{len(used)} slabs",
        "y_name": f"y in {lines} lines of 64 bytes",
    }


def numbers(s):
    return [float(v) for v in re.findall(r"\d+(?:\.\d+)?", s)]


def same(what, got, want):
    if got != want:
        sys.exit(f"FAIL {what}: the figure has {got!r}, the planner gives {want!r}")
    print(f"ok   {what}: {want if len(str(want)) < 90 else str(want)[:86] + ' ...'}")


def check(d):
    """Recompute every number the figure shows, without zmoe.plan, and then compare every string drawn."""
    U, tiles, H = 32, len(IDS[0]), 7168  # one token: every expert of it is one tile of one row block
    T = tiles * U
    ge, cut, tw = zc.cut_table([1] * tiles, U, G, zc.model(H, 0, 1))
    zc.check_table([1] * tiles, U, ge, cut, tw)
    same("the cut", d["cut"], list(cut))
    first, writers = tw[TILE]
    assert first <= RANK < first + writers, "the rank owns no unit of the tile"
    piece = (max(cut[RANK], TILE * U), min(cut[RANK + 1], (TILE + 1) * U))
    same("the piece of the tile and rank, on the work line", d["piece"], piece)
    slabs = sorted(t + first + k for t, (first, n) in enumerate(tw) for k in range(n))
    same("its slab, the slab cells, the unused ones", (d["slab"], d["cells"], d["unused"]),
         (TILE + RANK, slabs[-1] + 1, sorted(set(range(slabs[-1] + 1)) - set(slabs))))
    lines = H // 32
    R = min(G, 256, lines)
    q, r = divmod(lines, R)
    sizes = [q + (rho < r) for rho in range(R)]
    same("shares of y", d["shares"], [(sum(sizes[:rho]), sum(sizes[: rho + 1])) for rho in range(R)])
    same("neurons of a unit", (zp.NEURONS, d["words"][1][1]), (I // U, f"{I // U} neurons of one tile"))
    same("names", (d["line_name"], d["slab_name"], d["y_name"]),
         ("work line", f"{len(slabs)} slabs", f"y in {lines} lines of {32 * 2} bytes"))
    assert 0 <= UNIT < T and 0 <= REDUCER < R
    assert (len(IDS), tiles, G) == (1, 8, 6) and "one token with eight experts on six workgroups" in PROVENANCE
    assert len(d["words"]) == 5 and all(name in TITLE.lower() for name, _ in d["words"])  # the title names all five
    allowed = set(range(tiles)) | set(range(ge)) | set(slabs) | set(d["unused"]) | {T, tiles, len(slabs), lines, 64, I // U}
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


# Layout, shown px.  The line and its cells are those of cut.py, lower on the panel; the slabs and y as in reduce.py.
H = 380
M = style.MARGIN
X0, PITCH, CELL_W, CELL_H, MARK_W = line.X0, line.PITCH, line.CELL_W, line.CELL_H, line.MARK_W
ux = line.ux
Y0 = 106  # the work line
SLAB_Y, SLAB_W, SLAB_PITCH = 190, 44, 48
YS_Y = 278  # the strip of y
LIFT = 3


def word(c, x, y, name, gloss, top, bottom):
    """A word and its meaning, with a hairline at x from top to bottom that ends on the thing."""
    c.vrule(x, top, bottom - top, "ink")
    c.text(x + 7, y, name, "label", "medium")
    c.text(x + 7 + c.text_width(name + " ", "label", "medium") + 4, y, gloss, "label", "regular", "ink 2")


def bracket(c, x0, x1, y, up):
    """A rule from x0 to x1 with short ends toward the thing it spans."""
    c.hrule(x0, y, x1 - x0, "ink")
    for x in (x0, x1 - 1):
        c.vrule(x, y - 3 if up else y, 4, "ink")


def figure(d):
    c = Canvas(H)
    U, T, words = d["U"], d["T"], d["words"]
    c.text(M, 34, TITLE, "title", "semibold")

    # The work line, its tiles named over it and its ranges under it.
    for u in range(T):
        lift = LIFT if u == UNIT else 0
        c.rect(ux(u), Y0 - lift, CELL_W, CELL_H, "work 2" if d["owner"][u] % 2 else "work")
        if lift:
            c.outline(ux(u) - 1, Y0 - lift - 1, CELL_W + 2, CELL_H + 2, "ink")
    for t in range(d["tiles"]):
        c.text(ux(U * t + U / 2), Y0 - 14, f"tile {t}", "label", "regular", "ink" if t == TILE else "ink 2", "ms")
    for x in d["cut"][1:-1]:
        c.vrule(ux(x) - 1, Y0 - 3, CELL_H + 6, "ink", MARK_W)
    for w in range(d["g"]):
        mid = ux((d["cut"][w] + d["cut"][w + 1]) / 2)
        c.text(mid, Y0 + CELL_H + 28, f"workgroup {w}", "label", "regular", "ink 2", "ms")

    c.text(X0, 62, d["line_name"], "label", "regular", "ink 2")
    # Tile: its name underlined, as cut.py does for the tile of its traced unit.
    x = ux(U * TILE)
    c.hrule(x, Y0 - 9, PITCH * U - 0.5, "ink")
    word(c, x, 62, *words[0], 50, Y0 - 9)
    # Unit: one cell, lifted.
    word(c, ux(UNIT) + 0.5, 62, *words[1], 50, Y0 - LIFT - 1)
    # Piece: the units of the tile inside one range; its hairline goes on to the slab the piece writes.
    a, b = d["piece"]
    x = ux(a) + 2
    bracket(c, x, ux(b) - 0.5, Y0 + CELL_H + 8, up=True)
    word(c, x, SLAB_Y - 16, *words[2], Y0 + CELL_H + 8, SLAB_Y - 1)

    # The slabs, numbered; the unused index is an empty dashed cell.
    for i in range(d["cells"]):
        sx = X0 + SLAB_PITCH * i
        if i in d["unused"]:
            c.dashed(sx, SLAB_Y, SLAB_W, CELL_H)
        else:
            c.rect(sx, SLAB_Y, SLAB_W, CELL_H, "partial")
        c.text(sx + SLAB_W / 2, SLAB_Y + CELL_H + 16, str(i), "label", "regular", "ink 2", "ms")
    c.text(X0, SLAB_Y - 16, d["slab_name"], "label", "regular", "ink 2")
    sx = X0 + SLAB_PITCH * d["slab"]
    assert sx <= x < sx + SLAB_W, "the hairline of the piece misses its slab"
    c.outline(sx - 1, SLAB_Y - 1, SLAB_W + 2, CELL_H + 2, "ink")
    word(c, x, SLAB_Y + CELL_H + 40, *words[3], SLAB_Y + CELL_H + 1, SLAB_Y + CELL_H + 44)

    # y in its lines, cut into the reducers' shares.
    c.text(X0, YS_Y - 10, d["y_name"], "label", "regular", "ink 2")
    for a, b in d["shares"]:
        for v in range(a, b):
            c.rect(ux(v), YS_Y, CELL_W, CELL_H, "partial")
        if a:
            c.vrule(ux(a) - 1, YS_Y - 3, CELL_H + 6, "ink", MARK_W)
    a, b = d["shares"][REDUCER]
    x = ux(a) + 2
    bracket(c, x, ux(b) - 0.5, YS_Y + CELL_H + 8, up=True)
    word(c, x, YS_Y + CELL_H + 30, *words[4], YS_Y + CELL_H + 8, YS_Y + CELL_H + 34)

    for s, size, face in ((TITLE, "title", "semibold"), (PROVENANCE, "provenance", "regular")):
        assert M + c.text_width(s, size, face) <= style.WIDTH - M, f"this line is too long: {s}"
    c.text(M, H - 22, PROVENANCE, "provenance", "regular", "ink 2")
    return c


if __name__ == "__main__":
    review = sys.argv[sys.argv.index("--review") + 1] if "--review" in sys.argv else None
    d = data()
    check(d)
    im = engine.quantize(figure(d).im).convert("RGB")
    out = os.path.normpath(os.path.join(style.HERE, "..", "fig", "words.png"))
    im.save(out, optimize=True)
    print(f"{out}: {os.path.getsize(out)} bytes, {im.size[0]} x {im.size[1]} px")
    if review:
        im.save(os.path.join(review, "words.png"))
