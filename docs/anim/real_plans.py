"""This script draws real-plans.png, which shows the plans of a real 16-token and a real 64-token decode call,
with one row of 32 units per tile.

    PYTHONPATH=. python3 docs/anim/real_plans.py [--review DIR]

The plans are read from results/plans_decode.json.  check() asks the planner for the plan of the same rows
per expert and stops the script where a workgroup, a piece or a number in the figure differs.
"""

import json
import os
import re
import sys

import engine
import style
from engine import Canvas
from zmoe.plan import plan

SOURCE = os.path.normpath(os.path.join(style.HERE, "..", "..", "results", "plans_decode.json"))
CALLS = ["m16dec", "m64dec"]
EXPERTS, K = 256, 8  # the layer of the two calls: DeepSeek-V3's shape

TITLE = "Plans of two real decode calls"
KEY = "Each row is one tile of {} units. The two blues alternate from one workgroup to the next."
PROVENANCE = "Plans computed by the planner on the host for the routing of one recorded call each. They are not timing results."


def data():
    with open(SOURCE) as f:
        src = json.load(f)
    out = {}
    for name in CALLS:
        s = src[name]
        U, n = s["units_per_tile"], s["tiles"]
        owner = [[None] * U for _ in range(n)]  # rank of every unit
        sizes, two = set(), 0
        for la in s["launches"]:
            for t, a, b in la["pieces"]:
                owner[t][a:b] = [la["rank"]] * (b - a)
            if la["pieces"]:
                sizes.add(sum(b - a for _, a, b in la["pieces"]))
                two += len(la["pieces"]) > 1
        assert all(w is not None for row in owner for w in row), "a unit without a workgroup"
        ranks = 1 + max(w for row in owner for w in row)
        d = {"tokens": s["tokens"], "tiles": n, "U": U, "owner": owner, "ranks": ranks, "two": two, "sizes": sorted(sizes),
             "rows": [(e, r) for e, r in zip(s["tile_expert"], s["tile_rows"])]}
        if s["slices_per_tile"]:  # an aligned grid: the same slices in every tile
            row = owner[0]
            d["edges"] = [0] + [u for u in range(1, U) if row[u] != row[u - 1]] + [U]
            parts = " + ".join(str(b - a) for a, b in zip(d["edges"], d["edges"][1:]))
            d["name"] = f"{s['tokens']} tokens in {n} tiles cut {parts}"
            d["note"] = f"one slice for each of {ranks} workgroups"
        else:
            d["edges"] = [0, U]
            d["name"] = f"{s['tokens']} tokens in {n} tiles cut into shares of {' or '.join(map(str, d['sizes']))} units"
            d["note"] = f"{two} of the {ranks} workgroups have pieces of two tiles"
        out[name] = d
    return out


def numbers(s):
    return [float(v) for v in re.findall(r"\d+(?:\.\d+)?", s)]


def same(what, got, want):
    if got != want:
        sys.exit(f"FAIL {what}: the figure has {got!r}, the planner gives {want!r}")
    print(f"ok   {what}: {want if len(str(want)) < 90 else str(want)[:86] + ' ...'}")


def check(d):
    """Compare the planner's plan for the same rows per expert, unit by unit, then every string drawn."""
    allowed = {0}
    for name in CALLS:
        c = d[name]
        rows = [0] * EXPERTS
        for e, r in c["rows"]:
            rows[e] += r
        p = plan(rows, M=c["tokens"], K=K)  # the grid rule's own grid, as the kernel launches it
        same(f"{name}: tokens x experts per token", sum(rows), c["tokens"] * K)
        same(f"{name}: tiles, units of a tile, ranks", (c["tiles"], c["U"], c["ranks"]), (len(p.tiles), p.U, p.workers))
        owner = [[None] * p.U for _ in p.tiles]
        for w in range(p.workers):
            for t, a, b in p.pieces(w):
                owner[t][a:b] = [w] * (b - a)
        same(f"{name}: the rank of every unit", c["owner"], owner)
        sizes = sorted({p.cut[w + 1] - p.cut[w] for w in range(p.workers)})
        two = sum(len(p.pieces(w)) > 1 for w in range(p.workers))
        same(f"{name}: units per workgroup, workgroups with two pieces", (c["sizes"], c["two"]), (sizes, two))
        if p.slices:
            edges = [p.cut[w] for w in range(p.slices)] + [p.U]
            parts = " + ".join(str(b - a) for a, b in zip(edges, edges[1:]))
            want = f"{c['tokens']} tokens in {len(p.tiles)} tiles cut {parts}"
            note = f"one slice for each of {p.workers} workgroups"
        else:
            edges = [0, p.U]
            want = f"{c['tokens']} tokens in {len(p.tiles)} tiles cut into shares of {' or '.join(map(str, sizes))} units"
            note = f"{two} of the {p.workers} workgroups have pieces of two tiles"
        same(f"{name}: edges, name, note", (c["edges"], c["name"], c["note"]), (edges, want, note))
        allowed |= set(edges) | set(sizes) | {c["tokens"], len(p.tiles), len(p.tiles) - 1, p.workers, two}
        allowed |= {b - a for a, b in zip(edges, edges[1:])} | {-(-len(p.tiles) // 2) - 1, -(-len(p.tiles) // 2)}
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


# Layout, shown px.  A unit is 4 x 3 on a pitch of 4.5 x 3.5; a tile is one row.  Both plans have one scale, and
# the longer one is set in two columns.
M = style.MARGIN
GUTTER = 56  # the names of the first and last tile of a column, left of it
COLUMNS = [(76, 0), (340, 1), (548, 1)]  # x of the first unit, the call
GRID_Y = 122
UNIT_PITCH, UNIT_W, ROW_PITCH, ROW_H = 4.5, 4, 3.5, 3
ROWS = 75  # tiles of a column
H = GRID_Y + int(ROW_PITCH * ROWS) + 28 + 44


def figure(d):
    c = Canvas(H)
    c.text(M, 34, TITLE, "title", "semibold")
    first = [0, 0]  # the next tile of each call
    for x0, k in COLUMNS:
        p = d[CALLS[k]]
        U, t0 = p["U"], first[k]
        t1 = min(p["tiles"], t0 + (ROWS if k == 0 else -(-p["tiles"] // 2)))
        first[k] = t1
        if t0 == 0:
            room = min([x - GUTTER - 16 for x, other in COLUMNS if other > k] + [style.WIDTH - M]) - (x0 - GUTTER)
            assert max(c.text_width(p["name"], "label", "medium"), c.text_width(p["note"])) <= room, (p["name"], "runs into the next plan")
            c.text(x0 - GUTTER, 62, p["name"], "label", "medium")
            c.text(x0 - GUTTER, 82, p["note"], "label", "regular", "ink 2")
        # The units of a tile, over the plan.
        c.text(x0 - 8, GRID_Y - 18, "unit", "label", "regular", "ink 2", "rs")
        c.hrule(x0, GRID_Y - 10, UNIT_PITCH * U)
        for u in p["edges"]:
            c.vrule(x0 + UNIT_PITCH * u - (1 if u == U else 0), GRID_Y - 10, 5)
            c.text(x0 + UNIT_PITCH * u, GRID_Y - 18, str(u), "label", "regular", "ink 2", "ms")
        # One row per tile; a unit has the blue of its workgroup: even ranks one, odd ranks the other.
        for t in range(t0, t1):
            for u in range(U):
                role = "work 2" if p["owner"][t][u] % 2 else "work"
                c.rect(x0 + UNIT_PITCH * u, GRID_Y + ROW_PITCH * (t - t0), UNIT_W, ROW_H, role)
        bottom = GRID_Y + ROW_PITCH * (t1 - t0)
        c.text(x0 - 8, GRID_Y + 4, f"tile {t0}", "label", "regular", "ink 2", "rm")
        c.text(x0 - 8, bottom - 6, f"tile {t1 - 1}", "label", "regular", "ink 2", "rm")
    assert first == [d[name]["tiles"] for name in CALLS], "a tile is not drawn"
    units = {d[name]["U"] for name in CALLS}  # the key says what a row and the two blues are
    assert len(units) == 1, units
    key = KEY.format(units.pop())
    assert c.text_width(key) <= style.WIDTH - 2 * M, "the key is longer than the panel"
    c.text(M, H - 44, key, "label", "regular", "ink 2")
    assert c.text_width(PROVENANCE, "provenance") <= style.WIDTH - 2 * M, "the provenance line is too long"
    c.text(M, H - 22, PROVENANCE, "provenance", "regular", "ink 2")
    return c


if __name__ == "__main__":
    review = sys.argv[sys.argv.index("--review") + 1] if "--review" in sys.argv else None
    d = data()
    check(d)
    im = engine.quantize(figure(d).im).convert("RGB")
    out = os.path.normpath(os.path.join(style.HERE, "..", "fig", "real-plans.png"))
    im.save(out, compress_level=7)
    print(f"{out}: {os.path.getsize(out)} bytes, {im.size[0]} x {im.size[1]} px")
    if review:
        im.save(os.path.join(review, "real-plans.png"))
