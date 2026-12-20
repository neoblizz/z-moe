"""This script draws in-step.gif, in which two tiles of one expert share its weights only when
they sweep in step.

    PYTHONPATH=. python3 docs/anim/in_step.py [--review DIR]

The data is results/in_step_expert.csv (expert 1 of a real 576-token call in a build that stamps
its phases), results/bytes.csv and results/launch_timeline_m576.csv, and the layouts are the
planner's.  check() recomputes every number a frame carries and stops the script on a difference.
"""

import csv
import os
import sys

import style

style.TEXT_ON = style.TEXT_ON + [("ink 2", "hairline", 6)]  # the label inside the bar of the weights

from engine import Timeline, ease, lerp  # noqa: E402
from results import Checked  # noqa: E402  a canvas that stops on a number the check did not allow
from zmoe.kernel import cut as zc  # noqa: E402

RESULTS = os.path.join(style.HERE, "..", "..", "results")
BM, BLOCK = 64, 16  # rows of a tile, rows of a row block
STEP_US = 20  # one moving frame of a sweep

TITLE = "Two tiles of one expert reading its weights"
HEADS = ["66 rows of expert 1 in two tiles", "gate and up sweep through the expert's weights"]
WEIGHTS = "the expert's weights, 23.4 MB"
ROWS = {"before": ["64 rows, 4 blocks", "2 rows, 1 block"], "after": ["33 rows, 3 blocks", "33 rows, 3 blocks"]}
ENDS = {"before": ["ends 652.8 µs", "ends 491.8 µs"], "after": ["ends 536.4 µs", "ends 536.4 µs"]}
SOURCE = {"before": ["from memory", "from memory"], "after": ["from memory", "from the cache"]}
FORMULA = "tile, position = r % 2, r // 2"
SCALE = "1 s of animation = 250 µs"
AGAIN = "Before the even layout the call's 29 second tiles read 678.5 MB of weights again (12.5 % of its bytes)."
PROVENANCE = ("A real 576-token call on system B. The stamped build shows structure and is not a timing. "
              "Bytes are computed from counts.")
CAPTIONS = [  # one per step: out of step, the deal, in step; the finished picture carries the last
    "With 64 + 2 rows the short tile runs ahead and both read from memory.",
    "The even layout deals the rows in turn, which gives 33 + 33.",
    "The tiles sweep at the same speed and the second reads from the cache.",
]


def table(name):
    return list(csv.DictReader(open(os.path.join(RESULTS, name), newline="")))


def data():
    d = {"arms": {}}
    for r in table("in_step_expert.csv"):
        a = d["arms"].setdefault(r["arm"], {"rows": [], "blocks": [], "end": [], "start": []})
        a["rows"].append(int(r["rows"]))
        a["blocks"].append(int(r["row_blocks"]))
        a["end"].append(float(r["gate_up_end_us"]))
        a["start"].append(float(r["start_us"]))
        d["expert"], d["n"] = int(r["expert"]), int(r["expert_rows"])
    k = len(d["arms"]["before"]["rows"])
    # Where row r of the expert lies: (tile, position in the tile), by the planner, before and after.
    d["place"] = {arm: [divmod(zc.hot_pos(r, d["n"], BM, on), BM) for r in range(d["n"])]
                  for arm, on in (("before", False), ("after", True))}
    d["k"] = k
    b = [r for r in table("bytes.csv") if (r["point"], r["variant"]) == ("m576real", "default")][0]
    d["again_mb"], d["again_pct"] = float(b["second_tile_weights_mb"]), float(b["second_tile_weights_pct_of_counted"])
    tiles = [r["expert"] for r in table("launch_timeline_m576.csv") if r["arm"] == "before" and r["tile"]]
    d["second"] = len(tiles) - len(set(tiles))
    return d


def check(d):
    def same(what, got, want):
        if got != want:
            sys.exit(f"FAIL {what}: the frame has {got!r}, the source gives {want!r}")
        print(f"ok   {what}: {want}")

    n, k, arms = d["n"], d["k"], d["arms"]
    for arm, on in (("before", False), ("after", True)):
        a = arms[arm]
        same(f"{arm}: rows of the tiles, file and planner", a["rows"], zc.hot_rows(n, BM, on))
        same(f"{arm}: row blocks", a["blocks"], [-(-r // BLOCK) for r in a["rows"]])
        same(f"{arm}: rows by the planner's positions", [sum(t == j for t, _ in d["place"][arm]) for j in range(k)], a["rows"])
        same(f"{arm}: both tiles start at 0", a["start"], [0.0] * k)
        same(f"{arm}: labels of the rows", ROWS[arm],
             [f"{r} rows, {b} block{'s' if b > 1 else ''}" for r, b in zip(a["rows"], a["blocks"])])
        same(f"{arm}: ends of gate and up", ENDS[arm], [f"ends {e} µs" for e in a["end"]])
    same("the deal", d["place"]["after"], [(r % k, r // k) for r in range(n)])
    same("formula", FORMULA, f"tile, position = r % {k}, r // {k}")
    same("heads", HEADS[0], f"{n} rows of expert {d['expert']} in two tiles")
    each = d["again_mb"] / d["second"]  # MB of one expert's weights: what a second tile reads again
    shape = 3 * 7168 * 2048 * (4 + 8 / 32) / 8 / 1e6  # gate, up and down in MXFP4: 4 bits and a scale byte per 32
    same("the expert's weights", WEIGHTS, f"the expert's weights, {each:.1f} MB")
    same("the same by the layer's shape", f"{shape:.1f}", f"{each:.1f}")
    same("read again", AGAIN, f"Before the even layout the call's {d['second']} second tiles read {d['again_mb']} MB of weights "
         f"again ({d['again_pct']:.1f} % of its bytes).")
    same("scale", SCALE, f"1 s of animation = {STEP_US * 1000 // style.MOVE_MS} µs")
    a, b = arms["before"]["rows"], arms["after"]["rows"]
    want = [f"With {a[0]} + {a[1]} rows the short tile runs ahead and both read from memory.",
            f"The even layout deals the rows in turn, which gives {b[0]} + {b[1]}.", CAPTIONS[2]]
    same("captions", CAPTIONS, want)
    same("after: in step", len(set(arms["after"]["end"])), 1)
    ends = [e for a in arms.values() for e in a["end"]]
    allowed = {float(v) for v in a + b + ends + arms["before"]["blocks"] + arms["after"]["blocks"]}
    allowed |= {float(t) for t in range(0, int(max(ends)) + 1, STEP_US)}
    allowed |= {float(d["expert"]), float(n), float(k), round(each, 1), d["again_mb"], round(d["again_pct"], 1),
                float(d["second"]), 576.0, 1.0, float(STEP_US * 1000 // style.MOVE_MS)}
    return allowed


# Layout, shown px.  A row of the expert is a cell of 5 on a pitch of 6; a line of 16 cells is a row block.
H = 304
M = style.MARGIN
GRID_X, CELL, PITCH = M, 5, 6
LABEL_X, BAR_X, BAR_W, END_X, CLOCK_X = 126, 250, 350, 608, 330
LANE_Y, LANE_H, WEIGHTS_Y = [74, 138], 22, 106
DEAL = 10  # frames


def cell_xy(d, arm, tile, pos):
    """A place of a tile.  The tile's real row blocks are lines of 16 centered on its lane."""
    top = LANE_Y[tile] + (LANE_H - d["arms"][arm]["blocks"][tile] * PITCH + 1) / 2
    return GRID_X + (pos % BLOCK) * PITCH, top + (pos // BLOCK) * PITCH


def cells(d, arm, to=None, u=0.0):
    """Where the expert's rows are drawn, in the layout of arm or u of the way to the layout of to."""
    out = []
    for r in range(d["n"]):
        x, y = cell_xy(d, arm, *d["place"][arm][r])
        if to:
            x1, y1 = cell_xy(d, to, *d["place"][to][r])
            x, y = lerp(x, x1, ease(u)), lerp(y, y1, ease(u))
        out.append((x, y))
    return out


def frame(d, caption, arm, at=None, t=0.0, done=False, formula=False, again=False):
    """Draw one frame.

    arm: the layout whose tiles sweep.
    at: the cells on their way.  The frame then has no empty places and no labels of the rows.
    t: the clock in µs.
    done: the sweeps have ended and say where they read from."""
    c = Checked(H)
    a = d["arms"][arm]
    c.text(M, 34, TITLE, "title", "semibold")
    c.text(M, 60, HEADS[0], "label", "medium")
    c.text(BAR_X, 60, HEADS[1], "label", "medium")
    for j in range(d["k"]):
        if at is None:
            for pos in range(a["rows"][j], a["blocks"][j] * BLOCK):  # the empty places of a real row block
                c.outline(*cell_xy(d, arm, j, pos), CELL, CELL, "rule")
            c.text(LABEL_X, LANE_Y[j] + LANE_H / 2 - 1, ROWS[arm][j], "label", "regular", "ink 2", "lm")
    for x, y in at or cells(d, arm):
        c.rect(x, y, CELL, CELL, "work")
    c.rect(BAR_X, WEIGHTS_Y, BAR_W, LANE_H, "hairline")
    c.text(BAR_X + 8, WEIGHTS_Y + LANE_H / 2 - 1, WEIGHTS, "label", "regular", "ink 2", "lm")
    mid = WEIGHTS_Y + LANE_H / 2
    for j in range(d["k"]):
        u = min(1.0, t / a["end"][j])
        c.rect(BAR_X, LANE_Y[j], BAR_W * u, LANE_H, "work 2" if SOURCE[arm][j] == "from the cache" else "work")
        if t > 0:
            y0, y1 = (LANE_Y[0] - 3, mid) if j == 0 else (mid, LANE_Y[1] + LANE_H + 3)
            c.vrule(BAR_X + BAR_W * u - (style.MARK if u == 1 else style.MARK / 2), y0, y1 - y0, "ink", style.MARK)
        if u == 1:
            c.text(END_X, LANE_Y[j] + LANE_H / 2 - 1, ENDS[arm][j], "label", "medium", "ink", "lm")
        if done:
            c.text(BAR_X + 8, LANE_Y[j] + LANE_H / 2 - 1, SOURCE[arm][j], "label", "medium", "ink", "lm")
    c.text(CLOCK_X, 190, "clock", "label", "regular", "ink 2")
    c.text(CLOCK_X + 44, 190, f"{t:.1f} µs", "label", "mono")
    clock_end = CLOCK_X + 44 + c.text_width("000.0 µs", "label", "mono")
    assert c.w - M - c.text_width(SCALE) >= clock_end + 16, "the scale runs into the clock"
    c.text(c.w - M, 190, SCALE, "label", "regular", "ink 2", "rs")
    if formula:
        c.text(M, 190, FORMULA, "label", "mono")
    if again:
        c.text(M, 216, AGAIN, "label", "regular", "ink 2")
    assert len(caption) <= style.CAPTION_MAX, (len(caption), caption)
    c.text(M, H - 44, caption, "caption", "medium")
    assert c.text_width(PROVENANCE, "provenance") <= style.WIDTH - 2 * M, "the provenance line is too long"
    c.text(M, H - 22, PROVENANCE, "provenance", "regular", "ink 2")
    return c


def timeline(d):
    tl, cap = Timeline(), CAPTIONS
    end = {arm: max(a["end"]) for arm, a in d["arms"].items()}
    tl.add(frame(d, cap[2], "after", t=end["after"], done=True, formula=True, again=True), style.FIRST_HOLD_MS, "finished")

    # Out of step: the clock runs linearly, 20 µs a frame; a reader is as far as its share of the sweep.
    tl.add(frame(d, cap[0], "before"), 1200, "out of step")
    for t in range(STEP_US, int(end["before"]) + 1, STEP_US):
        tl.add(frame(d, cap[0], "before", t=float(t)), style.MOVE_MS, "out of step")
    tl.add(frame(d, cap[0], "before", t=end["before"], done=True), 1800, "out of step")

    # The deal: row r goes to tile r % 2, position r // 2.
    tl.add(frame(d, cap[1], "before", formula=True), 400, "deal")
    for f in range(1, DEAL):
        tl.add(frame(d, cap[1], "after", at=cells(d, "before", "after", f / DEAL), formula=True), style.MOVE_MS, "deal")
    tl.add(frame(d, cap[1], "after", formula=True), 1500, "deal")

    # In step.
    tl.add(frame(d, cap[2], "after", formula=True), 400, "in step")
    for t in range(STEP_US, int(end["after"]) + 1, STEP_US):
        tl.add(frame(d, cap[2], "after", t=float(t), formula=True), style.MOVE_MS, "in step")
    tl.add(frame(d, cap[2], "after", t=end["after"], done=True, formula=True, again=True), style.LAST_HOLD_MS, "in step")
    return tl


if __name__ == "__main__":
    d = data()
    Checked.allowed = check(d)
    review = sys.argv[sys.argv.index("--review") + 1] if "--review" in sys.argv else None
    timeline(d).publish("in-step", review)
