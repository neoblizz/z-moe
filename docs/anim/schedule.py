"""This script draws schedule.gif, which shows the same six tiles handed out whole in turn and cut by
work into four equal shares.

    PYTHONPATH=. python3 docs/anim/schedule.py [--review DIR]

Every number in a frame comes from data(), which asks the planner.  check_numbers.py recomputes them.
"""

import os
import sys

import style
from engine import Canvas, Timeline, ease, lerp
from zmoe.plan import plan

ROWS = [64, 16, 16, 32, 16, 48]  # token rows of six experts: one tile each in the 64-row build
G = 4

TITLE = "Two schedules of six tiles on four workgroups"
LINE_NAME = "the six tiles of the call on one line, in cost blocks"
NAMES = ["whole tiles handed out in turn", "one line cut into four equal shares"]
PROVENANCE = ("Six tiles with 4, 1, 1, 2, 1 and 3 row blocks on four workgroups. "
              "Costs are computed by the planner and are not measured.")
CAPTIONS = [
    "A lane ends at the total cost of its workgroup. Dashed cells are idle.",
    "A tile with more row blocks costs more and is drawn longer.",
    "Each workgroup takes the next whole tile.",
    "Three cuts make four equal shares. One cut snaps to a tile boundary.",
    "Each workgroup takes one share. Tiles 1 and 4 have two writers each.",
]


def data():
    """The plan and what the frames show of it, all in cost blocks."""
    p = plan(ROWS, M=sum(ROWS), K=1, g=G, bm=64, direct=False)
    cost = list(p.tile_cost)
    start = [sum(cost[:t]) for t in range(len(cost))]
    total = sum(cost)

    def on_line(tile, u0, u1):  # a piece -> (tile, start on the cost line, length)
        return (tile, start[tile] + cost[tile] * u0 / p.U, cost[tile] * (u1 - u0) / p.U)

    turn = [[on_line(t, 0, p.U) for t in range(w, len(cost), G)] for w in range(G)]
    shares = [[on_line(*piece) for piece in p.pieces(w)] for w in range(G)]
    return {
        "blocks": list(p.blocks),
        "cost": cost,
        "start": start,
        "total": total,
        "turn": turn,
        "turn_ends": [sum(c for _, _, c in lane) for lane in turn],
        "shares": shares,
        "share_ends": [p.cost(w) for w in range(G)],
        "ideal": [w * total / G for w in range(1, G)],
        "cuts": [on_line(p.cut[w] // p.U, p.cut[w] % p.U, p.U)[1] if p.cut[w] % p.U else start[p.cut[w] // p.U] for w in range(1, G)],
        "cut_units": list(p.cut),
        "two_writers": [t for t in range(len(cost)) if p.writers(t)[1] > 1],
    }


# Layout, shown px.  One cost block is 3 px everywhere, so a tile keeps its length wherever it goes.
PXB = 3
H = 390
M = style.MARGIN
LINE_X, LINE_Y = M, 92
LANE_H, LANE_PITCH = 22, 28
LABEL_W = 84  # the column of lane names in front of a lane group
GROUPS = [(M + LABEL_W, 184), (M + 360 + LABEL_W, 184)]  # cost 0 of the first lane of the two lane groups
AXIS_TICKS = [0, 25, 50, 75]
LINE_TICKS = [0, 50, 100, 150, 200]
DEAL, DEAL_GAP = 5, 3  # frames a tile takes to its lane, frames between two tiles
SHARE, SHARE_GAP = 10, 3  # the same for a share
DROP, DROP_PX, STEP = 4, 12, 3  # frames and px of a cut mark's drop, frames of the snap


def num(v):
    return str(int(v)) if float(v).is_integer() else f"{v:.1f}"


def shade(tile):
    return "work" if tile % 2 == 0 else "work 2"


def line_xy(c0):
    return LINE_X + PXB * c0, LINE_Y


def lane_xy(group, lane, c0):
    x0, y0 = GROUPS[group]
    return x0 + PXB * c0, y0 + lane * LANE_PITCH


def bar(c, x, y, tile, length, number=True):
    """A tile or a part of one.  It is as long as its cost, has its number inside and has its own
    shade of blue."""
    c.rect(x, y, PXB * length - 1, LANE_H, shade(tile))
    if number:
        c.text(x + (PXB * length - 1) / 2, y + LANE_H / 2 - 1, str(tile), "label", "medium", "ink", "mm")


def static(c, d, caption):
    c.text(M, 34, TITLE, "title", "semibold")
    c.text(M, 62, LINE_NAME, "label", "medium")
    c.hrule(LINE_X, LINE_Y + LANE_H + 8, PXB * d["total"])
    for v in LINE_TICKS + [d["total"]]:
        c.vrule(LINE_X + PXB * v - (1 if v == d["total"] else 0), LINE_Y + LANE_H + 8, 5)
        c.text(LINE_X + PXB * v, LINE_Y + LANE_H + 26, num(v), "label", "regular", "ink 2", "ms")
    for g in range(2):
        x0, y0 = GROUPS[g]
        c.text(x0 - LABEL_W, y0 - 12, NAMES[g], "label", "medium")
        for w in range(G):
            c.text(x0 - LABEL_W, y0 + w * LANE_PITCH + LANE_H / 2 - 1, f"workgroup {w}", "label", "regular", "ink 2", "lm")
        ya = y0 + G * LANE_PITCH - (LANE_PITCH - LANE_H) + 6
        c.hrule(x0, ya, PXB * AXIS_TICKS[-1] + 1)
        for v in AXIS_TICKS:
            c.vrule(x0 + PXB * v, ya, 5)
            c.text(x0 + PXB * v, ya + 18, num(v), "label", "regular", "ink 2", "ms")
        c.text(x0 - LABEL_W, ya + 18, "cost blocks", "label", "regular", "ink 2", "ls")
    assert len(caption) <= style.CAPTION_MAX, (len(caption), caption)
    c.text(M, H - 44, caption, "caption", "medium")
    c.text(M, H - 22, PROVENANCE, "provenance", "regular", "ink 2")
    assert M + c.text_width(PROVENANCE, "provenance") <= style.WIDTH - M, "the provenance line is too long"


def ends(c, d, group, idle):
    """Write the end of every lane at the bar end, or after a dashed cell that is narrower than 40 px.
    Idle is an empty dashed cell up to the longest lane."""
    vals = d["turn_ends"] if group == 0 else d["share_ends"]
    longest = max(vals)
    for w, v in enumerate(vals):
        x, y = lane_xy(group, w, v)
        gap = PXB * (longest - v)
        if idle and gap >= 12:
            c.dashed(x, y, gap - 1, LANE_H)
        inside = idle and gap >= 40
        c.text(x + 6 if inside or not idle else x + gap + 6, y + LANE_H / 2 - 1, num(v), "label", "medium", "ink", "lm")


def in_lanes(d, g):
    """The bars of a lane group at rest, as (tile, length, x, y)."""
    out = []
    for w, lane in enumerate([d["turn"], d["shares"]][g]):
        at = 0
        for tile, _, length in lane:
            out.append((tile, length, *lane_xy(g, w, at)))
            at += length
    return out


def on_the_way(d, g, f, frames, gap):
    """The bars of a lane group f frames into the move from the line to the lanes.  A tile (group 0) or a
    share (group 1) starts gap frames after the one before it and takes the given number of frames, eased."""
    out = []
    lanes = [d["turn"], d["shares"]][g]
    # The lowest lane goes first, round after round, so that no bar crosses one that has arrived.
    order = sorted((k, -w) for w, lane in enumerate(lanes) for k in range(len(lane) if g == 0 else 1))
    for w, lane in enumerate(lanes):
        at = 0
        for k, (tile, c0, length) in enumerate(lane):
            u = (f - gap * order.index((k if g == 0 else 0, -w))) / frames
            x0, y0 = line_xy(c0)
            x1, y1 = lane_xy(g, w, at)
            if u > 0:
                out.append((tile, length, lerp(x0, x1, ease(u)), lerp(y0, y1, ease(u))))
            at += length
    return out


def frame(d, caption, bars=(), marks=(), labels=(), cut=False, done=(False, False)):
    """Draw one frame.

    bars: everything off the line, as (tile, length, x, y).
    marks: the cut marks as (cost, lift in px).  A mark on its way down passes behind the tiles, as does a
    bar that leaves the line.
    labels: the numbers over the marks.
    cut: the line shows the two parts of a cut tile.
    done: a group has its lane ends written."""
    c = Canvas(H)
    static(c, d, caption)

    def mark(cost, lift):
        c.vrule(LINE_X + PXB * cost - 1, LINE_Y - 6 - lift, LANE_H + 12, "ink", style.MARK)

    for cost, lift in marks:
        if lift > 0:
            mark(cost, lift)
    leaving = [b for b in bars if b[3] < LINE_Y + LANE_H]  # a bar that leaves the line comes out from behind it
    for tile, length, x, y in leaving:
        bar(c, x, y, tile, length, number=False)
    if cut:
        for lane in d["shares"]:
            for tile, c0, length in lane:
                bar(c, *line_xy(c0), tile, length)
    else:
        for t, c0 in enumerate(d["start"]):
            bar(c, *line_xy(c0), t, d["cost"][t])
    for g in range(2):
        if done[g]:
            ends(c, d, g, idle=g == 0)
    for tile, length, x, y in bars:
        if (tile, length, x, y) not in leaving:
            bar(c, x, y, tile, length)
    for i, (cost, lift) in enumerate(marks):
        if lift <= 0:
            mark(cost, lift)
        if labels:
            c.text(LINE_X + PXB * cost, LINE_Y - 11, labels[i], "label", "mono", "ink", "ms")
    return c


def finished(d, caption):
    return frame(d, caption, in_lanes(d, 0) + in_lanes(d, 1), [(x, 0) for x in d["cuts"]], [num(x) for x in d["cuts"]],
                 cut=True, done=(True, True))


def timeline(d):
    tl = Timeline()
    cap = CAPTIONS
    tl.add(finished(d, cap[0]), style.FIRST_HOLD_MS, "finished")
    tl.add(frame(d, cap[1]), 2400, "tiles")

    # Whole tiles in turn: tile t goes to lane t mod 4.
    tl.add(frame(d, cap[2]), 400, "in turn")
    for f in range(1, 5 * DEAL_GAP + DEAL + 1):
        tl.add(frame(d, cap[2], on_the_way(d, 0, f, DEAL, DEAL_GAP)), style.MOVE_MS, "in turn")
    turn = in_lanes(d, 0)
    tl.add(frame(d, cap[2], turn, done=(True, False)), 1300, "in turn")

    # The cut: three marks drop at the ideal cuts; the second steps to the tile boundary one block away.
    tl.add(frame(d, cap[3], turn, done=(True, False)), 400, "cut")
    ideal, cuts = d["ideal"], d["cuts"]
    for f in range(1, len(ideal) + DROP - 1):  # the frame after the last one here is the hold
        marks = [(x, DROP_PX * (1 - ease((f - i) / DROP))) for i, x in enumerate(ideal) if f > i]
        tl.add(frame(d, cap[3], turn, marks, done=(True, False)), style.MOVE_MS, "cut")
    at_ideal = [(x, 0) for x in ideal]
    tl.add(frame(d, cap[3], turn, at_ideal, [num(x) for x in ideal], cut=True, done=(True, False)), 500, "cut")
    for f in range(1, STEP + 1):
        marks = [(lerp(x, y, ease(f / STEP)), 0) for x, y in zip(ideal, cuts)]
        labels = [num(y if f == STEP else x) for x, y in zip(ideal, cuts)]
        tl.add(frame(d, cap[3], turn, marks, labels, cut=True, done=(True, False)), style.MOVE_MS, "cut")
    at_cuts, labels = [(x, 0) for x in cuts], [num(x) for x in cuts]
    tl.add(frame(d, cap[3], turn, at_cuts, labels, cut=True, done=(True, False)), 1220, "cut")

    # The four shares go to their lanes.
    tl.add(frame(d, cap[4], turn, at_cuts, labels, cut=True, done=(True, False)), 400, "shares")
    for f in range(1, (G - 1) * SHARE_GAP + SHARE):
        bars = turn + on_the_way(d, 1, f, SHARE, SHARE_GAP)
        tl.add(frame(d, cap[4], bars, at_cuts, labels, cut=True, done=(True, False)), style.MOVE_MS, "shares")
    tl.add(finished(d, cap[4]), style.LAST_HOLD_MS, "shares")
    return tl


if __name__ == "__main__":
    review = sys.argv[sys.argv.index("--review") + 1] if "--review" in sys.argv else None
    timeline(data()).publish("schedule", review)
