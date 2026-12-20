"""This script draws unit.gif, in which one piece computes gate and up for its own neurons, keeps h and uses it
in the down projection.

    PYTHONPATH=. python3 docs/anim/unit.py [--review DIR]

Every number in a frame comes from data(), which asks the planner and reads the results/ directory.  check()
recomputes the numbers and stops on a difference.
"""

import csv
import os
import sys

import style
from engine import Canvas, Timeline, ease, lerp
from zmoe.plan import NEURONS, plan

RESULTS = os.path.join(style.HERE, "..", "..", "results")
DOCS = os.path.join(style.HERE, "..")
TOKENS, TOPK, EXPERTS, GRID = 4096, 8, 256, 256  # 4,096 balanced tokens: every expert gets 128 rows
PER_K_STEP = 256  # matrix instructions of a wavefront in one K step
PER_K_STEP_SAYS = "256 matrix instructions per wavefront at 4,096 balanced tokens"  # docs/glossary.md, "K step"

TITLE = "The three matrix products of one piece"
NOT_TO_SCALE = "the matrices are not to scale"
HEADS = ["gate and up in {gp} passes of {gu} units", "h stays in place", "down in {dp} passes of {dc:,} columns"]
OVER = ["the tile's {rows} rows of x", "gate", "up", "{units} units of {neurons} neurons", "the piece's slab of {H:,} columns"]
UNDER = ["the gate and up weights of {gu} units", "the down weights"]
K_LINES = ["K = {H:,} columns in {gk} steps", "K = {I:,} neurons in {dk} steps"]
STRIP = "the passes of one traced wavefront drawn to scale"
BOTH = "{gp} gate and up passes and {dp} down passes"
COUNT = [("gate and up pass", " of {gp}"), ("down pass", " of {dp}")]  # the number between them is set in mono
PROVENANCE = ("At 4,096 balanced tokens a workgroup owns one whole {rows}-row tile. The strip is a trace on system B "
              "and is not a timing.")
CAPTIONS = [
    "A piece computes h from gate and up, then uses it in its down passes.",
    "Pass 1 of {gp} computes gate and up for {gu} units in {gk} K steps.",
    "After each pass the workgroup keeps h = silu(gate) * up for {gu} units.",
    "The {I:,} neurons of h are now K of the down projection.",
    "Each of the {dp} down passes stores {dc:,} output columns to the slab.",
]
FILL = {"launch": "neutral", "gate_up_pass": "work", "activation": "neutral", "hand_over": "neutral",
        "down_pass": "work 2", "slab_store": "partial", "flag_and_reduction": "partial"}


def data():
    with open(os.path.join(RESULTS, "passes_one_wavefront.csv"), newline="") as f:
        seg = [dict(kind=r["kind"], a=int(r["start_tick"]), b=int(r["end_tick"]), n=int(r["pass"] or 0),
                    mi=int(r["matrix_instructions"])) for r in csv.DictReader(f)]
    p = plan([TOKENS * TOPK // EXPERTS] * EXPERTS, M=TOKENS, K=TOPK, g=GRID)
    gate = [s for s in seg if s["kind"] == "gate_up_pass"]
    down = [s for s in seg if s["kind"] == "down_pass"]
    n = {
        "rows": p.bm, "units": p.U, "neurons": NEURONS, "H": p.H, "I": p.U * NEURONS,
        "gp": len(gate), "gu": p.U // len(gate), "gk": gate[0]["mi"] // PER_K_STEP,
        "dp": len(down), "dc": p.H // len(down), "dk": down[0]["mi"] // PER_K_STEP,
    }
    return {"seg": seg, "gate": gate, "down": down, "end": seg[-1]["b"], "plan": p, "n": n,
            "text": {
                "heads": [s.format(**n) for s in HEADS], "over": [s.format(**n) for s in OVER],
                "under": [s.format(**n) for s in UNDER], "k": [s.format(**n) for s in K_LINES],
                "both": BOTH.format(**n), "provenance": PROVENANCE.format(**n),
                "captions": [s.format(**n) for s in CAPTIONS],
            }}


def check(d):
    """Check every number of a frame against the planner and the files it comes from."""
    p, n, seg, t = d["plan"], d["n"], d["seg"], d["text"]
    assert p.workers == GRID and all(p.pieces(w) == [(w, 0, p.U)] for w in range(GRID))  # one whole tile each
    assert len(p.tiles) == EXPERTS and all(rows == 128 for _, rows in p.tiles)
    assert len(seg) == 46 and all(x["b"] == y["a"] for x, y in zip(seg, seg[1:])) and seg[0]["a"] == 0
    assert [s["n"] for s in d["gate"]] == list(range(1, 9)) and [s["n"] for s in d["down"]] == list(range(1, 15))
    assert {s["mi"] for s in d["gate"]} == {14336} and {s["mi"] for s in d["down"]} == {4096}
    assert sum(s["mi"] for s in seg) == 172032 and all(s["mi"] == 0 for s in seg if "pass" not in s["kind"])
    with open(os.path.join(DOCS, "glossary.md"), encoding="utf-8") as f:
        assert PER_K_STEP_SAYS in f.read() and PER_K_STEP_SAYS.startswith(str(PER_K_STEP))
    want = {"rows": 128, "units": 32, "neurons": 64, "H": 7168, "I": 2048, "gp": 8, "gu": 4, "gk": 56,
            "dp": 14, "dc": 512, "dk": 16}
    assert n == want, n
    assert n["gp"] * n["gu"] == n["units"] and n["dp"] * n["dc"] == n["H"]
    assert n["H"] // n["gk"] == n["I"] // n["dk"] == 128 and n["H"] % n["gk"] == 0 == n["I"] % n["dk"]  # one K step
    assert t["heads"] == ["gate and up in 8 passes of 4 units", "h stays in place", "down in 14 passes of 512 columns"]
    assert t["k"] == ["K = 7,168 columns in 56 steps", "K = 2,048 neurons in 16 steps"]
    assert t["captions"][1] == "Pass 1 of 8 computes gate and up for 4 units in 56 K steps."
    assert t["captions"][2] == "After each pass the workgroup keeps h = silu(gate) * up for 4 units."
    assert t["captions"][4] == "Each of the 14 down passes stores 512 output columns to the slab."
    assert t["both"] == "8 gate and up passes and 14 down passes"
    assert "2,048 neurons" in t["captions"][3] and "128-row" in t["provenance"] and "128 rows" in t["over"][0]
    assert t["over"][3] == "32 units of 64 neurons" and "7,168" in t["over"][4] and "4 units" in t["under"][0]
    for s in t["captions"]:
        assert len(s) <= style.CAPTION_MAX, (len(s), s)
    print("check: every number of unit agrees with the planner and results/")


# Layout, shown px.  A K step of gate and up is 4 px wide, a unit column of h 4 px, a K step of down 8 px
# (two units), a group of output columns 16 px.  The matrices are not to scale.
H = 342
M = style.MARGIN
XA, XG, XU, XH, XS = M, 256, 284, 314, 476  # x and its bands, the two accumulators, h, the slab
ROW_Y, ROW_H = 92, 36
BAND_Y, BAND_H = [134, 150], 12
STRIP_Y, STRIP_H, STRIP_W = 242, 22, 672
SWEEP = 2  # K steps of gate and up per moving frame
CLOSE, HOP_MS = 5, 160


def cells(c, x, y, n, pitch, h, filled, on, off="hairline"):
    """n cells in a row, the first `filled` of them in the role `on`."""
    for i in range(n):
        c.rect(x + pitch * i, y, pitch - 0.5, h, on if i < filled else off)


def level(c, x, y, n, pitch, share, role):
    """An accumulator, n columns that fill from the floor up."""
    cells(c, x, y, n, pitch, ROW_H, 0, role)
    full = round(ROW_H * share * 2) / 2
    for i in range(n):
        c.rect(x + pitch * i, y + ROW_H - full, pitch - 0.5, full, role)


def frame(d, caption, sweep1=None, acc=0.0, close=None, h=None, sweep2=None, grow=0.0, stored=None, mark=None,
          k_of_h=True, cursor=0):
    """Draw one frame.

    sweep1, sweep2: the K steps of gate and up, and of down, that are read.  With None, all are read.
    cursor: 1 or 2, the sweep that shows its K cursor.
    acc: how full the two accumulators are.
    close: how far the accumulators are on their way into h (0..1).
    h: the unit columns of h that are filled.
    grow: how full the group of output columns after the stored ones is.
    stored: the groups in the slab.
    mark: the pass that is lifted in the strip, as (kind, number).
    k_of_h: h is named as K."""
    n, t = d["n"], d["text"]
    h = n["units"] if h is None else h
    stored = n["dp"] if stored is None else stored
    c = Canvas(H)
    c.text(M, 34, TITLE, "title", "semibold")
    c.text(c.w - M, 34, NOT_TO_SCALE, "label", "regular", "ink 2", "rs")
    for x, s, limit in zip((XA, XH, XS), t["heads"], (XH - 8, XS - 8, c.w - M)):
        assert x + c.text_width(s, "label", "medium") <= limit, f"this head runs into the next: {s}"
        c.text(x, 62, s, "label", "medium")
    for x, s, anchor in zip((XA, XG + 8, XU + 8, XH, XS), t["over"], ("ls", "ms", "ms", "ls", "ls")):
        c.text(x, 84, s, "label", "regular", "ink 2", anchor)
    c.text(XA, 180, t["under"][0], "label", "regular", "ink 2")
    c.text(XH, 180, t["under"][1], "label", "regular", "ink 2")
    c.text(XA, 200, t["k"][0], "label", "regular")
    if k_of_h:
        c.text(XH, 200, t["k"][1], "label", "regular")

    # gate and up: x and the two weight bands share K; the two accumulators fill as K is swept.
    read = n["gk"] if sweep1 is None else sweep1
    cells(c, XA, ROW_Y, n["gk"], 4, ROW_H, read, "neutral")
    for y in BAND_Y:
        cells(c, XA, y, n["gk"], 4, BAND_H, read, "neutral")
    for x in (XG, XU):
        level(c, x, ROW_Y, n["gu"], 4, 0.0 if close is not None else acc, "work")
    cells(c, XH, ROW_Y, n["units"], 4, ROW_H, h, "work")
    if close is not None:  # the two full accumulators on their way into the next columns of h
        for x in (XG, XU):
            cells(c, lerp(x, XH + 4 * h, ease(close)), ROW_Y, n["gu"], 4, ROW_H, n["gu"], "work")
    if cursor == 1:
        c.vrule(XA + 4 * sweep1 - 1, ROW_Y - 4, BAND_Y[1] + BAND_H + 4 - (ROW_Y - 4), "ink", style.MARK)

    # down: h is the operand and its neurons are K; a group of output columns fills, then it is in the slab.
    read = n["dk"] if sweep2 is None else sweep2
    cells(c, XH, BAND_Y[0], n["dk"], 8, BAND_H, read, "neutral")
    cells(c, XS, ROW_Y, n["dp"], 16, ROW_H, stored, "partial")
    if grow:
        full = round(ROW_H * grow * 2) / 2
        c.rect(XS + 16 * stored, ROW_Y + ROW_H - full, 15.5, full, "work 2")
    if cursor == 2:
        c.vrule(XH + 8 * sweep2 - 1, ROW_Y - 4, BAND_Y[0] + BAND_H + 4 - (ROW_Y - 4), "ink", style.MARK)

    # The strip: one traced wavefront's segments, as long as their ticks; the pass at work is lifted.
    c.text(M, STRIP_Y - 10, STRIP, "label", "medium")
    for s in d["seg"]:
        x0, x1 = M + STRIP_W * s["a"] / d["end"], M + STRIP_W * s["b"] / d["end"]
        lift = 3 if mark == (s["kind"], s["n"]) else 0
        c.rect(x0, STRIP_Y - lift, x1 - x0, STRIP_H, FILL[s["kind"]])
        if lift:
            c.outline(round(x0 * 2) / 2 - 1, STRIP_Y - lift - 1, round(x1 * 2) / 2 - round(x0 * 2) / 2 + 2, STRIP_H + 2, "ink")
    if mark:
        words, of = COUNT[mark[0] == "down_pass"]
        x, y = M + STRIP_W, STRIP_Y - 10
        c.text(x, y, of.format(**n), "label", "regular", "ink", "rs")
        x -= c.text_width(of.format(**n))
        c.text(x, y, str(mark[1]), "label", "mono", "ink", "rs")
        digits = len(of.format(**n).split()[-1])  # room for the widest number, so that the words stand still
        c.text(x - digits * c.text_width("0", "label", "mono") - 5, y, words, "label", "regular", "ink", "rs")
    else:
        c.text(M + STRIP_W, STRIP_Y - 10, t["both"], "label", "regular", "ink 2", "rs")
    assert len(caption) <= style.CAPTION_MAX, (len(caption), caption)
    c.text(M, H - 44, caption, "caption", "medium")
    c.text(M, H - 22, t["provenance"], "provenance", "regular", "ink 2")
    assert M + c.text_width(t["provenance"], "provenance") <= style.WIDTH - M, "the provenance line is too long"
    return c


def timeline(d):
    n, cap = d["n"], d["text"]["captions"]
    tl = Timeline()
    tl.add(frame(d, cap[0]), style.FIRST_HOLD_MS, "finished")

    # Pass 1 of gate and up: the K cursor crosses x and both weight bands, two K steps in a frame.
    first = dict(h=0, sweep2=0, stored=0, mark=("gate_up_pass", 1), k_of_h=False)
    tl.add(frame(d, cap[1], sweep1=0, cursor=1, **first), 400, "gate and up")
    for k in range(SWEEP, n["gk"] + 1, SWEEP):
        tl.add(frame(d, cap[1], sweep1=k, cursor=1, acc=k / n["gk"], **first), style.MOVE_MS, "gate and up")

    # The two accumulators close into four columns of h; the other seven passes are cuts.
    tl.add(frame(d, cap[2], acc=1.0, **first), 400, "h")
    for f in range(1, CLOSE):
        tl.add(frame(d, cap[2], close=f / CLOSE, **first), style.MOVE_MS, "h")
    rest = dict(sweep2=0, stored=0, k_of_h=False)
    tl.add(frame(d, cap[2], h=n["gu"], mark=("gate_up_pass", 1), **rest), 400, "h")
    for k in range(2, n["gp"] + 1):
        ms = 400 if k == n["gp"] else HOP_MS
        tl.add(frame(d, cap[2], h=n["gu"] * k, mark=("gate_up_pass", k), **rest), ms, "passes")

    # Pass 1 of down: the K cursor crosses h, one K step in a frame; the first group of columns fills.
    one = dict(stored=0, mark=("down_pass", 1))
    tl.add(frame(d, cap[3], sweep2=0, cursor=2, **one), 1200, "K")
    for k in range(1, n["dk"] + 1):
        tl.add(frame(d, cap[3], sweep2=k, cursor=2, grow=k / n["dk"], **one), style.MOVE_MS, "K")
    tl.add(frame(d, cap[4], grow=1.0, **one), 400, "store")
    tl.add(frame(d, cap[4], stored=1, mark=("down_pass", 1)), 500, "store")
    for k in range(2, n["dp"] + 1):
        tl.add(frame(d, cap[4], stored=k, mark=("down_pass", k)), HOP_MS, "stores")
    tl.add(frame(d, cap[0]), style.LAST_HOLD_MS, "finished again")
    return tl


if __name__ == "__main__":
    review = sys.argv[sys.argv.index("--review") + 1] if "--review" in sys.argv else None
    d = data()
    check(d)
    timeline(d).publish("unit", review)
