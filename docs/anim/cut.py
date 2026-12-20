"""This script draws cut.gif, in which eight tiles of 32 units become one line of 256 units that is cut
for six workgroups by arithmetic.

    PYTHONPATH=. python3 docs/anim/cut.py [--review DIR]

Every number in a frame comes from data(), which asks the planner.  check_numbers.py recomputes them.
"""

import sys

import style
from engine import Canvas, Timeline, ease, lerp
from zmoe.plan import plan_topk

IDS = [[3, 17, 42, 99, 128, 200, 201, 255]]  # the eight experts of one token, of 256
EXPERTS = 256
G = 6
UNIT = 100  # the unit that is traced back to its tile

TITLE = "A work line of 256 units cut for six workgroups"
PROVENANCE = "One token and its eight experts on six workgroups, with the kernel's equal-unit cut."
CAPTIONS = [
    "The number under a mark is cut[w], the first unit of workgroup w.",
    "Each of the eight experts of the token is one tile of 32 units.",
    "The tiles are laid end to end, so that unit = 32 x tile + slice.",
    "Workgroup w owns the units from cut[w] to cut[w + 1].",
    "A divmod gives the tile of a unit without a table or a search.",
]


def data():
    p = plan_topk(IDS, EXPERTS, g=G)
    tiles = p.T // p.U
    return {
        "tiles": tiles,
        "U": p.U,
        "T": p.T,
        "g": p.workers,
        "cut": list(p.cut),
        "ideal": [w * p.T / p.workers for w in range(p.workers + 1)],
        "formula": f"cut[w] = w * {p.T} // {p.workers}",
        "owner": [w for w in range(p.workers) for _ in range(p.cut[w], p.cut[w + 1])],
        "unit": UNIT,
        "divmod": divmod(UNIT, p.U),
        "divmod_text": f"divmod({UNIT}, {p.U}) = ({UNIT // p.U}, {UNIT % p.U})",
        "gloss": f"unit {UNIT} is slice {UNIT % p.U} of tile {UNIT // p.U}",
    }


# Layout, shown px.  A unit is 2 x 14 on a pitch of 2.5 (4 x 28 canvas px on a pitch of 5).
H = 284
M = style.MARGIN
X0, Y0 = 40, 72  # the first unit of the line
PITCH, CELL_W, CELL_H = 2.5, 2, 14
ROW_PITCH = 18  # the eight rows before they are flattened
MARK_W = 1.5
SLIDE, DROP, DROP_PX, STEP, RISE, RISE_PX = 10, 4, 8, 3, 3, 3


def num(v):
    return str(int(v)) if float(v).is_integer() else f"{v:.1f}"


def ux(u):
    return X0 + PITCH * u


def row_xy(d, t, u):
    """Tile t on its way from its row to the line.  It moves right along its row and then up."""
    right, up = PITCH * d["U"] * t, ROW_PITCH * t
    s = ease(u) * (right + up)
    return X0 + min(s, right), Y0 + up - max(0.0, s - right)


def frame(d, caption, at=None, rows=False, ruler=False, formula=False, marks=(), values=(), owned=False,
          pick=0.0, traced=False):
    """Draw one frame.

    at: the top left corner of every tile.  By default the tiles are on the line.
    rows: the tiles are named beside their rows.
    ruler: the tiles are named over the line, with the ruler under it.
    marks: the cut marks as (unit, lift in px).
    values: the numbers under the cut marks.
    owned: every range has its workgroup and its blue.
    pick: how far the traced unit is lifted, in px.
    traced: the divmod of the traced unit is written out."""
    c = Canvas(H)
    U, T = d["U"], d["T"]
    at = at or [(ux(U * t), Y0) for t in range(d["tiles"])]
    c.text(M, 34, TITLE, "title", "semibold")
    for u in range(T):
        x, y = at[u // U]
        role = "work 2" if owned and d["owner"][u] % 2 else "work"
        lift = pick if u == d["unit"] else 0
        c.rect(x + PITCH * (u % U), y - lift, CELL_W, CELL_H, role)
        if lift:
            c.outline(x + PITCH * (u % U) - 1, y - lift - 1, CELL_W + 2, CELL_H + 2, "ink")
    for t in range(d["tiles"]):
        if rows:
            c.text(at[t][0] + PITCH * U + 8, at[t][1] + CELL_H / 2 - 1, f"tile {t}", "label", "regular", "ink 2", "lm")
        if ruler:
            mine = traced and t == d["divmod"][0]
            c.text(ux(U * t + U / 2), Y0 - 14, f"tile {t}", "label", "regular", "ink" if mine else "ink 2", "ms")
            if mine:
                c.hrule(ux(U * t), Y0 - 9, PITCH * U - 0.5, "ink")
    if ruler:
        c.hrule(X0, Y0 + CELL_H + 6, PITCH * T)
        for t in range(d["tiles"] + 1):
            c.vrule(ux(U * t) - (0.5 if t == d["tiles"] else 0), Y0 + CELL_H + 6, 5)
        for v in (0, T):
            c.text(ux(v), Y0 + CELL_H + 40, num(v), "label", "mono", "ink", "ms")
    for i, (unit, lift) in enumerate(marks):
        c.vrule(ux(unit) - 1, Y0 - 3 - lift, CELL_H + 27, "ink", MARK_W)
        if values:
            c.text(ux(unit), Y0 + CELL_H + 40, values[i], "label", "mono", "ink", "ms")
    if owned:
        for w in range(d["g"]):
            mid = (d["cut"][w] + d["cut"][w + 1]) / 2
            c.text(ux(mid), Y0 + CELL_H + 62, f"workgroup {w}", "label", "regular", "ink 2", "ms")
    if formula:
        c.text(M, Y0 + CELL_H + 94, d["formula"], "label", "mono")
    if traced:
        c.text(M, Y0 + CELL_H + 120, d["divmod_text"], "label", "mono")
        w = c.text_width(d["divmod_text"], "label", "mono")
        c.text(M + w + 16, Y0 + CELL_H + 120, d["gloss"], "label", "regular", "ink 2")
    assert len(caption) <= style.CAPTION_MAX, (len(caption), caption)
    c.text(M, H - 44, caption, "caption", "medium")
    c.text(M, H - 22, PROVENANCE, "provenance", "regular", "ink 2")
    assert M + c.text_width(PROVENANCE, "provenance") <= style.WIDTH - M, "the provenance line is too long"
    return c


def finished(d, caption, **more):
    inner = d["cut"][1:-1]
    return frame(d, caption, ruler=True, formula=True, marks=[(x, 0) for x in inner], values=[num(x) for x in inner],
                 owned=True, **more)


def timeline(d):
    tl = Timeline()
    cap = CAPTIONS
    n = d["tiles"]
    tl.add(finished(d, cap[0]), style.FIRST_HOLD_MS, "finished")
    rows = [(X0, Y0 + ROW_PITCH * t) for t in range(n)]
    tl.add(frame(d, cap[1], at=rows, rows=True), 2400, "tiles")

    # Flatten: tile after tile, one frame apart; tile 0 is where it belongs.
    tl.add(frame(d, cap[2], at=rows, rows=True), 400, "flatten")
    for f in range(1, n - 2 + SLIDE + 1):
        at = [row_xy(d, t, (f - (t - 1)) / SLIDE) for t in range(n)]
        tl.add(frame(d, cap[2], at=at), style.MOVE_MS, "flatten")
    tl.add(frame(d, cap[2], ruler=True), 1400, "flatten")

    # Cut: the marks drop at w * T / g and step left onto the floor, which is what // does.
    ideal, cuts = d["ideal"][1:-1], d["cut"][1:-1]
    tl.add(frame(d, cap[3], ruler=True, formula=True), 400, "cut")
    for f in range(1, len(ideal) - 1 + DROP + 1):
        marks = [(x, DROP_PX * (1 - ease((f - i) / DROP))) for i, x in enumerate(ideal) if f > i]
        tl.add(frame(d, cap[3], ruler=True, formula=True, marks=marks), style.MOVE_MS, "cut")
    at_ideal = [(x, 0) for x in ideal]
    tl.add(frame(d, cap[3], ruler=True, formula=True, marks=at_ideal, values=[num(x) for x in ideal]), 600, "cut")
    for f in range(1, STEP + 1):
        marks = [(lerp(x, y, ease(f / STEP)), 0) for x, y in zip(ideal, cuts)]
        values = [num(y if f == STEP else x) for x, y in zip(ideal, cuts)]
        tl.add(frame(d, cap[3], ruler=True, formula=True, marks=marks, values=values), style.MOVE_MS, "cut")
    tl.add(finished(d, cap[3]), 1800, "cut")

    # One unit is traced back to its tile.
    tl.add(finished(d, cap[4]), 400, "unit")
    for f in range(1, RISE + 1):
        tl.add(finished(d, cap[4], pick=RISE_PX * ease(f / RISE)), style.MOVE_MS, "unit")
    tl.add(finished(d, cap[4], pick=RISE_PX, traced=True), style.LAST_HOLD_MS, "unit")
    return tl


if __name__ == "__main__":
    review = sys.argv[sys.argv.index("--review") + 1] if "--review" in sys.argv else None
    timeline(data()).publish("cut", review)
