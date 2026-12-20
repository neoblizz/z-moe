"""This script draws grid.gif, in which the line of 256 units of cut.gif is cut for 6, 8, 12 and 256
workgroups by the same division.

    PYTHONPATH=. python3 docs/anim/grid.py [--review DIR]

Every number in a frame comes from data(), which asks the planner.  check() recomputes them from the
planner's own functions in zmoe.kernel.cut and stops the script on a difference.
"""

import os
import re
import sys

import cut as line  # the pilot drawing: the same call, the same line at the same place and scale
import engine
import style
from engine import Canvas, Timeline, ease, lerp
from zmoe.kernel import cut as zc
from zmoe.plan import plan_topk

IDS, EXPERTS = line.IDS, line.EXPERTS  # one token and its eight experts, of 256
GRIDS = [6, 8, 12, 256]

TITLE = "A work line of 256 units cut for g workgroups"
PROVENANCE = ("One token and its eight experts, cut by the planner. "
              "Every g gives a correct y, but the last bits can differ between grids.")
CAPTIONS = {
    0: "A square marks a seam, which is a cut that falls inside a tile.",
    6: "At g = 6, four cuts fall inside tiles. Each is a seam and adds a slab.",
    8: "At g = 8, the cuts fall on the tile boundaries and there is no seam.",
    12: "At g = 12, eight cuts fall inside tiles.",
    256: "At g = 256, each workgroup owns one unit, and the sum has 256 slabs.",
}
MOVING = "From g = {} to g = {} the cut marks move and the units stay in place."
WORDS = {0: "no", 4: "four", 8: "eight"}


def data():
    out = {"grids": GRIDS}
    for g in GRIDS:
        p = plan_topk(IDS, EXPERTS, g=g)
        sizes = sorted({p.cut[w + 1] - p.cut[w] for w in range(p.workers)})
        each = " or ".join(map(str, sizes)) + (" unit each" if sizes == [1] else " units each")
        seams = f"{p.seams} seams" if p.seams else "no seam"
        out[g] = {
            "g": p.workers,
            "cut": list(p.cut),
            "seams": [x for x in p.cut[1:-1] if x % p.U],  # the cuts inside a tile
            "slabs": p.slabs,
            "owner": [w for w in range(p.workers) for _ in range(p.cut[w], p.cut[w + 1])],
            "formula": f"cut[w] = w * {p.T} // {p.workers}",
            "gloss": f"{each}, {seams}, {p.slabs} slabs",
        }
        out.update(tiles=len(p.tiles), U=p.U, T=p.T, formula=f"cut[w] = w * {p.T} // g")
    return out


def numbers(s):
    return [float(v) for v in re.findall(r"\d+(?:\.\d+)?", s)]


def same(what, got, want):
    if got != want:
        sys.exit(f"FAIL {what}: the frame has {got!r}, the planner gives {want!r}")
    print(f"ok   {what}: {want if len(str(want)) < 90 else str(want)[:86] + ' ...'}")


def check(d):
    """Recompute every number a frame can show, without zmoe.plan, and then compare every string drawn."""
    U, tiles = 32, len(IDS[0])  # one token: every expert of it is one tile of one row block
    T = tiles * U
    allowed = set(range(tiles + 1)) | {T}
    for g in GRIDS:
        ge, cut, tw = zc.cut_table([1] * tiles, U, g, zc.model(7168, 0, 1))
        zc.check_table([1] * tiles, U, ge, cut, tw)
        same(f"g = {g}: the cut by the planner's table", d[g]["cut"], list(cut))
        same(f"g = {g}: the cut by the division", d[g]["cut"], [w * T // g for w in range(g + 1)])
        seams = [x for x in cut[1:-1] if x % U]
        slabs = sum(n for _, n in tw)  # one slab per writer of a tile
        sizes = sorted({b - a for a, b in zip(cut, cut[1:])})
        same(f"g = {g}: seams, slabs", (len(d[g]["seams"]), d[g]["slabs"]), (len(seams), slabs))
        same(f"g = {g}: slabs = tiles + seams", slabs, tiles + len(seams))
        each = " or ".join(map(str, sizes)) + (" unit each" if sizes == [1] else " units each")
        same(f"g = {g}: gloss", d[g]["gloss"], f"{each}, {len(seams)} seams, {slabs} slabs".replace(", 0 seams", ", no seam"))
        same(f"g = {g}: formula", d[g]["formula"], f"cut[w] = w * {T} // {g}")
        allowed |= set(cut) | set(sizes) | {g, len(seams), slabs} | set(range(g))
        if g in WORDS or len(seams) in WORDS:
            word = WORDS[len(seams)]
            assert word in CAPTIONS[g] or word == "no" and "no seam" in CAPTIONS[g], (g, word, CAPTIONS[g])
        if sizes == [1]:
            assert f"owns one unit, and the sum has {slabs} slabs" in CAPTIONS[g], (g, slabs, CAPTIONS[g])
        assert CAPTIONS[g].startswith(f"At g = {g}, "), (g, CAPTIONS[g])
    same("grids", sorted(k for k in CAPTIONS if k), GRIDS)
    same("title", TITLE, f"A work line of {T} units cut for g workgroups")
    assert f"its {WORDS[tiles]} experts" in PROVENANCE, PROVENANCE
    same("formula of a move", d["formula"], f"cut[w] = w * {T} // g")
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


# Layout, shown px: the line, its ruler and its marks are those of cut.py.
H = line.H
M = style.MARGIN
X0, Y0, PITCH, CELL_W, CELL_H, MARK_W = line.X0, line.Y0, line.PITCH, line.CELL_W, line.CELL_H, line.MARK_W
ux, num = line.ux, line.num
SEAM_W, SEAM_H = 5, 5  # a seam: a small aqua block on top of the cut mark, one more slab
SLIDE = 8  # frames of a move from one grid to the next


def frame(d, caption, g, marks=None):
    """Draw one frame.

    g: the grid at rest, with its formula, numbers, shares and seams.
    marks: the cut marks on their way, in units.  The cells are then one blue, and the formula has
    no number for g."""
    c = Canvas(H)
    U, T, e = d["U"], d["T"], d[g]
    rest = marks is None
    c.text(M, 34, TITLE, "title", "semibold")
    for u in range(T):
        c.rect(ux(u), Y0, CELL_W, CELL_H, "work 2" if rest and e["owner"][u] % 2 else "work")
    for t in range(d["tiles"]):
        c.text(ux(U * t + U / 2), Y0 - 14, f"tile {t}", "label", "regular", "ink 2", "ms")
    c.hrule(X0, Y0 + CELL_H + 6, PITCH * T)
    for t in range(d["tiles"] + 1):
        c.vrule(ux(U * t) - (0.5 if t == d["tiles"] else 0), Y0 + CELL_H + 6, 5)
    for v in (0, T):
        c.text(ux(v), Y0 + CELL_H + 40, num(v), "label", "mono", "ink", "ms")
    few = e["g"] <= 16  # a mark and a number per cut; else every cell is its own range
    for x in (e["cut"][1:-1] if rest and few else marks or []):
        c.vrule(ux(x) - 1, Y0 - 3, CELL_H + 27, "ink", MARK_W)
    if rest:
        for x in e["seams"]:
            wide = SEAM_W if few else CELL_W
            c.rect(ux(x) - 0.25 - wide / 2 if few else ux(x), Y0 - 3 - SEAM_H - (0 if few else 1), wide, SEAM_H, "partial")
        width = PITCH * T / e["g"]
        full = c.text_width(f"workgroup {e['g'] - 1}") + 12 <= width
        for w in range(e["g"] if few else 0):
            a, b = e["cut"][w], e["cut"][w + 1]
            if w:
                c.text(ux(a), Y0 + CELL_H + 40, num(a), "label", "mono", "ink", "ms")
            name = f"workgroup {w}" if full or w == 0 and c.text_width("workgroup 0") <= width else str(w)
            c.text(ux((a + b) / 2), Y0 + CELL_H + 62, name, "label", "regular", "ink 2", "ms")
        if not few:
            c.text(ux(T / 2), Y0 + CELL_H + 62, f"workgroups 0 to {e['g'] - 1}", "label", "regular", "ink 2", "ms")
    c.text(M, Y0 + CELL_H + 94, e["formula"] if rest else d["formula"], "label", "mono")
    if rest:
        w = c.text_width(e["formula"], "label", "mono")
        c.text(M + w + 16, Y0 + CELL_H + 94, e["gloss"], "label", "regular", "ink 2")
    assert len(caption) <= style.CAPTION_MAX, (len(caption), caption)
    c.text(M, H - 44, caption, "caption", "medium")
    c.text(M, H - 22, PROVENANCE, "provenance", "regular", "ink 2")
    assert M + c.text_width(PROVENANCE, "provenance") <= style.WIDTH - M, "the provenance line is too long"
    return c


def timeline(d):
    tl = Timeline()
    cap, T = CAPTIONS, d["T"]
    tl.add(frame(d, cap[0], 6), style.FIRST_HOLD_MS, "finished")
    tl.add(frame(d, cap[6], 6), 1800, "g = 6")
    for a, b in ((6, 8), (8, 12)):
        # The marks stand at w * T / g while g grows: they slide left, and new ones come in from the right.
        move = MOVING.format(a, b)
        tl.add(frame(d, move, a, marks=d[a]["cut"][1:-1]), 400, f"to g = {b}")
        for f in range(1, SLIDE):
            g = lerp(a, b, ease(f / SLIDE))
            tl.add(frame(d, move, a, marks=[w * T / g for w in range(1, b) if w < g]), style.MOVE_MS, f"to g = {b}")
        tl.add(frame(d, cap[b], b), 2200, f"g = {b}")
    tl.add(frame(d, cap[256], 256), style.LAST_HOLD_MS, "g = 256")
    return tl


if __name__ == "__main__":
    review = sys.argv[sys.argv.index("--review") + 1] if "--review" in sys.argv else None
    d = data()
    check(d)
    tl = timeline(d)
    tl.publish("grid", review)
    png = os.path.normpath(os.path.join(style.HERE, "..", "fig", "grid.png"))  # frame 0 again, at another zlib level
    engine.quantize(tl.frames[0][0]).convert("RGB").save(png, compress_level=8)
    print(f"{png}: {os.path.getsize(png)} bytes")
