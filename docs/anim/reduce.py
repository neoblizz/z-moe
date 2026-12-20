"""This script draws reduce.gif, in which twelve pieces store to twelve private slabs, six flags are set and six
reducers sum equal shares of y.

    PYTHONPATH=. python3 docs/anim/reduce.py [--review DIR]

Every number in a frame comes from data(), which asks the planner.  check() recomputes them from the
planner's own functions in zmoe.kernel.cut and stops the script on a difference.
"""

import re
import sys

import cut as line  # the pilot drawing: the same call and the same line
import engine
import style
from engine import Canvas, Timeline, ease
from zmoe.kernel import cut as zc
from zmoe.plan import plan_topk

IDS, EXPERTS, G = line.IDS, line.EXPERTS, line.G  # one token and its eight experts, of 256, on six workgroups
LINE = 210  # the line of y whose sources are drawn

TITLE = "Reduction without atomics for one token on six workgroups"
PROVENANCE = ("The planner's plan for one token with eight experts on six workgroups. "
              "The order of the flags was not measured.")
CAPTIONS = [
    "Twelve pieces store to twelve slabs, and six reducers sum them into y.",
    "Every piece stores to its own slab, whose index is tile + rank.",
    "A workgroup stores its slabs, then sets its flag with a plain store.",
    "Six reducers take equal shares of y and write every line once.",
]
WORDS = {6: "six", 8: "eight", 12: "twelve"}


def data():
    p = plan_topk(IDS, EXPERTS, g=G)
    pieces = [(t, w, a, b, p.slab(t, w)) for w in range(p.workers) for t, a, b in p.pieces(w)]
    lines = p.M * (p.H // 32)
    shares = [p.share(rho) for rho in range(p.reducers)]
    sizes = [b - a for a, b in shares]
    used = sorted(s for *_, s in pieces)
    return {
        "tiles": len(p.tiles),
        "U": p.U,
        "T": p.T,
        "g": p.workers,
        "cut": list(p.cut),
        "owner": [w for w in range(p.workers) for _ in range(p.cut[w], p.cut[w + 1])],
        "pieces": pieces,  # (tile, rank, first unit, end unit, slab), in the order of the line
        "cells": max(used) + 1,
        "unused": [i for i in range(max(used) + 1) if i not in used],
        "lines": lines,
        "reducers": p.reducers,
        "shares": shares,
        "line": LINE,
        "slab_name": f"{len(pieces)} slabs, one per piece, indexed by tile + rank",
        "flag_name": "flags",
        "y_name": f"y in {lines} lines of 64 bytes",
        "line_name": f"line {LINE} is the sum of {len(pieces)} slabs in a fixed order",
        "sizes": [f"{n} lines" for n in sizes],
    }


def numbers(s):
    return [float(v) for v in re.findall(r"\d+(?:\.\d+)?", s)]


def same(what, got, want):
    if got != want:
        sys.exit(f"FAIL {what}: the frame has {got!r}, the planner gives {want!r}")
    print(f"ok   {what}: {want if len(str(want)) < 90 else str(want)[:86] + ' ...'}")


def check(d):
    """Recompute every number a frame can show, without zmoe.plan, and then compare every string drawn."""
    U, tiles, H = 32, len(IDS[0]), 7168  # one token: every expert of it is one tile of one row block
    T = tiles * U
    ge, cut, tw = zc.cut_table([1] * tiles, U, G, zc.model(H, 0, 1))
    zc.check_table([1] * tiles, U, ge, cut, tw)
    same("the cut", d["cut"], list(cut))
    pieces = []
    for w in range(ge):  # walk the range of rank w across the tile boundaries
        u = cut[w]
        while u < cut[w + 1]:
            t = u // U
            stop = min(cut[w + 1], (t + 1) * U)
            pieces.append((t, w, u - t * U, stop - t * U, t + w))
            u = stop
    same("pieces as (tile, rank, first unit, end unit, slab)", d["pieces"], pieces)
    same("pieces = writers of all tiles", len(pieces), sum(n for _, n in tw))
    slabs = [s for *_, s in pieces]
    same("no two pieces share a slab", len(set(slabs)), len(slabs))
    same("slab cells, unused indices", (d["cells"], d["unused"]), (max(slabs) + 1, sorted(set(range(max(slabs) + 1)) - set(slabs))))
    lines = 1 * (H // 32)  # one token row of H bf16 values, 32 to a line of 64 bytes
    R = min(G, 256, lines)  # reducers: at most one per compute unit and one per line of y
    q, r = divmod(lines, R)
    sizes = [q + (rho < r) for rho in range(R)]
    shares = [(sum(sizes[:rho]), sum(sizes[: rho + 1])) for rho in range(R)]
    same("lines of y, reducers", (d["lines"], d["reducers"]), (lines, R))
    same("shares of y", d["shares"], shares)
    same("share sizes", d["sizes"], [f"{n} lines" for n in sizes])
    same("names", (d["slab_name"], d["y_name"], d["line_name"]),
         (f"{len(pieces)} slabs, one per piece, indexed by tile + rank", f"y in {lines} lines of {32 * 2} bytes",
          f"line {LINE} is the sum of {len(pieces)} slabs in a fixed order"))
    assert 0 <= LINE < lines
    assert WORDS[R].capitalize() + " reducers" in CAPTIONS[3] and f"{WORDS[tiles]} experts on {WORDS[G]} workgroups" in PROVENANCE
    same("title", TITLE, f"Reduction without atomics for one token on {WORDS[G]} workgroups")
    same("caption of the finished picture", CAPTIONS[0],
         f"{WORDS[len(pieces)].capitalize()} pieces store to {WORDS[len(slabs)]} slabs, and {WORDS[R]} reducers sum them into y.")
    allowed = set(range(tiles)) | set(range(ge)) | set(slabs) | set(d["unused"]) | set(sizes) | {len(pieces), lines, 64, LINE}
    drawn, text = [], engine.Canvas.text

    def recording(self, x, y, s, *a, **k):
        drawn.append(s)
        return text(self, x, y, s, *a, **k)

    engine.Canvas.text = recording
    try:
        frames = len(timeline(d).frames)
    finally:
        engine.Canvas.text = text
    seen = {v for s in drawn for v in numbers(s)}
    same(f"numbers in the {frames} frames that the planner does not give", sorted(seen - allowed), [])


# Layout, shown px.  The work line is that of cut.py; y has the same cells, one per line of 64 bytes.
H = 386
M = style.MARGIN
X0, Y0, PITCH, CELL_W, CELL_H, MARK_W = line.X0, line.Y0, line.PITCH, line.CELL_W, line.CELL_H, line.MARK_W
ux = line.ux
FLAG, FLAG_Y = 10, Y0 + CELL_H + 28
SLAB_Y, SLAB_W, SLAB_PITCH = 162, 44, 48  # a slab cell is as high as the line, so a block leaves it from behind
BUS_Y = SLAB_Y + CELL_H + 44
YS_Y = BUS_Y + 34  # the strip of y
DROP, FALL, FALL_PX, FILL = 6, 4, 8, 12  # frames of a block's way, of a mark's fall, its height, frames of the sum


def slab_xy(i):
    return X0 + SLAB_PITCH * i, SLAB_Y


def frame(d, caption, blocks=None, flags=True, marks=None, comb=True, fill=1.0):
    """Draw one frame.

    blocks: slab -> top left corner of its aqua block.  By default every block is in its cell.
    flags: the flags are set.
    marks: the cuts of y as (line, lift in px).  By default all are down.
    comb: the sources of one line are drawn.
    fill: how much of every share of y is summed."""
    c = Canvas(H)
    U, T = d["U"], d["T"]
    c.text(M, 34, TITLE, "title", "semibold")
    for t in range(d["tiles"]):
        c.text(ux(U * t + U / 2), Y0 - 14, f"tile {t}", "label", "regular", "ink 2", "ms")
    for w in range(d["g"]):
        mid = ux((d["cut"][w] + d["cut"][w + 1]) / 2)
        c.text(mid, Y0 + CELL_H + 20, f"rank {w}", "label", "regular", "ink 2", "ms")
        if flags:
            c.rect(mid - FLAG / 2, FLAG_Y, FLAG, FLAG, "neutral")
        else:
            c.outline(mid - FLAG / 2, FLAG_Y, FLAG, FLAG, "rule")
    c.text(X0, FLAG_Y + FLAG - 1, d["flag_name"], "label", "regular", "ink 2")
    c.text(X0, SLAB_Y - 10, d["slab_name"], "label", "medium")
    for i in range(d["cells"]):
        x, y = slab_xy(i)
        if i in d["unused"]:
            c.dashed(x, y, SLAB_W, CELL_H)
        else:
            c.outline(x, y, SLAB_W, CELL_H, "rule")
        c.text(x + SLAB_W / 2, y + CELL_H + 16, str(i), "label", "medium", "ink", "ms")
    for t, w, _, _, s in d["pieces"]:
        c.text(slab_xy(s)[0] + SLAB_W / 2, SLAB_Y + CELL_H + 34, f"{t} + {w}", "label", "regular", "ink 2", "ms")
    c.text(X0, YS_Y - 10, d["y_name"], "label", "medium")
    if comb:
        xs = [slab_xy(s)[0] + SLAB_W / 2 for *_, s in d["pieces"]]
        for x in xs:  # a rule under the slabs with a tick for each, as under the line of cut.py, and one way down
            c.vrule(x - 0.5, BUS_Y - 5, 5)
        c.hrule(min(xs) - 0.5, BUS_Y, max(xs) - min(xs) + 1)
        c.vrule(ux(d["line"]) + 0.5, BUS_Y, YS_Y - BUS_Y - 1)
        c.text(ux(d["line"]) - 8, YS_Y - 10, d["line_name"], "label", "regular", "ink 2", "rs")
        left = ux(d["line"]) - 8 - c.text_width(d["line_name"])
        assert X0 + c.text_width(d["y_name"], "label", "medium") + 16 <= left, "the two names over y touch"
    for (a, b), size in zip(d["shares"], d["sizes"]):
        done = a + (b - a) * fill
        for v in range(a, b):
            c.rect(ux(v), YS_Y, CELL_W, CELL_H, "partial" if v < done else "hairline")
        rho = d["shares"].index((a, b))
        c.text(ux((a + b) / 2), YS_Y + CELL_H + 22, f"reducer {rho}", "label", "regular", "ink 2", "ms")
        c.text(ux((a + b) / 2), YS_Y + CELL_H + 40, size, "label", "regular", "ink 2", "ms")
    if comb:
        c.outline(ux(d["line"]) - 1, YS_Y - 1, CELL_W + 2, CELL_H + 2, "ink")
    cuts = [(a, 0) for a, _ in d["shares"][1:]] if marks is None else marks
    for v, lift in cuts:
        c.vrule(ux(v) - 1, YS_Y - 3 - lift, CELL_H + 12, "ink", MARK_W)
    # The blocks, then the line over them: a block on its way comes out from behind the line.
    at = {s: slab_xy(s) for *_, s in d["pieces"]} if blocks is None else blocks
    for x, y in at.values():
        c.rect(x, y, SLAB_W, CELL_H, "partial")
    for u in range(T):
        c.rect(ux(u), Y0, CELL_W, CELL_H, "work 2" if d["owner"][u] % 2 else "work")
    for x in d["cut"][1:-1]:
        c.vrule(ux(x) - 1, Y0 - 3, CELL_H + 9, "ink", MARK_W)
    assert len(caption) <= style.CAPTION_MAX, (len(caption), caption)
    c.text(M, H - 44, caption, "caption", "medium")
    c.text(M, H - 22, PROVENANCE, "provenance", "regular", "ink 2")
    assert M + c.text_width(PROVENANCE, "provenance") <= style.WIDTH - M, "the provenance line is too long"
    return c


def timeline(d):
    tl = Timeline()
    cap = CAPTIONS
    tl.add(frame(d, cap[0]), style.FIRST_HOLD_MS, "finished")
    empty = dict(flags=False, marks=[], comb=False, fill=0.0)

    # The pieces store: one block per piece, in the order of the line, one frame apart.
    tl.add(frame(d, cap[1], blocks={}, **empty), 1200, "slabs")
    n = len(d["pieces"])
    for f in range(1, n - 1 + DROP + 1):
        at = {}
        for k, (t, _, a, b, s) in enumerate(d["pieces"]):
            if f > k:
                x0, (x1, y1) = ux(U_mid(d, t, a, b)) - SLAB_W / 2, slab_xy(s)
                u = ease((f - k) / DROP)
                at[s] = (x0 + (x1 - x0) * u, Y0 + (y1 - Y0) * u)
        tl.add(frame(d, cap[1], blocks=at, **empty), style.MOVE_MS, "slabs")
    tl.add(frame(d, cap[1], **empty), 1800, "slabs")

    # The flags: one frame.
    tl.add(frame(d, cap[2], **dict(empty, flags=True)), 2200, "flags")

    # The sum: the cuts of y fall, one line shows its sources, the six shares fill together.
    lines = [a for a, _ in d["shares"][1:]]
    for f in range(1, len(lines) - 1 + FALL + 1):
        marks = [(v, FALL_PX * (1 - ease((f - i) / FALL))) for i, v in enumerate(lines) if f > i]
        tl.add(frame(d, cap[3], marks=marks, comb=False, fill=0.0), style.MOVE_MS, "sum")
    tl.add(frame(d, cap[3], comb=False, fill=0.0), 400, "sum")
    tl.add(frame(d, cap[3], fill=0.0), 1400, "sum")
    for f in range(1, FILL):
        tl.add(frame(d, cap[3], fill=f / FILL), style.MOVE_MS, "sum")
    tl.add(frame(d, cap[0]), style.LAST_HOLD_MS, "sum")
    return tl


def U_mid(d, t, a, b):
    """The middle of a piece on the work line, in units."""
    return d["U"] * t + (a + b) / 2


if __name__ == "__main__":
    review = sys.argv[sys.argv.index("--review") + 1] if "--review" in sys.argv else None
    d = data()
    check(d)
    timeline(d).publish("reduce", review)
