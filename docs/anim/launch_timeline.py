"""launch-timeline.png: the 256 launch ids of a real 576-token call, before and after the even layout.

    PYTHONPATH=. python3 docs/anim/launch_timeline.py [--review DIR]

One row per launch id, sorted by its end of work: blue to the end of work, empty (the surface) to the end of the flag
wait, aqua to the end.  The data is results/launch_timeline_m576.csv (a build that stamps its phases,
medians over 12 launches).  check() recomputes every number of the frame and stops on a difference.
"""

import csv
import os
import re
import sys

import style
from engine import Canvas, quantize

RESULTS = os.path.join(style.HERE, "..", "..", "results")
ARMS = ["before", "after"]

TITLE = "One call, 256 launch ids: work, then the sum"
NAMES = {"before": "before the even layout", "after": "after the even layout"}
LAST = {"before": "last end of work 1,006 µs", "after": "last end of work 979 µs"}
IDLE = "48 launch ids own no tile"
EMPTY = "empty: waiting for flags"  # the stretch between a row's blue and its aqua; said once, in the first panel
HEAVY = {"before": "45 tiles of 4 row blocks", "after": "22 tiles of 4 row blocks"}
WORK, SUM, ROWS = "work", "the sum", "256 rows, sorted by end of work"
BEFORE = "1,006 before"
CAPTION = "Rows dealt evenly: the last end of work moves from 1,006 to 979 µs."
PROVENANCE = "A real 576-token call on system B, medians of 12 launches. Stamped build: structure, not a timing."
TICKS = [0, 200, 400, 600, 800, 1000]
WORK_OF_IDLE_US, EMPTY_TO_US = 3, 680  # an id without a tile: its work ends inside 3 µs, its flag wait after 680


def load():
    """Per arm: the launch ids sorted by end of work, as (start, end of work, end of flag wait, end, row blocks)."""
    d = {a: [] for a in ARMS}
    for r in csv.DictReader(open(os.path.join(RESULTS, "launch_timeline_m576.csv"), newline="")):
        d[r["arm"]].append((float(r["work_end_us"]), int(r["launch_id"]), float(r["start_us"]),
                            float(r["flag_wait_end_us"]), float(r["end_us"]), int(r["row_blocks"] or 0)))
    return {a: [(s, w, f, e, b) for w, _, s, f, e, b in sorted(v)] for a, v in d.items()}


def check(d):
    def same(what, got, want):
        if got != want:
            sys.exit(f"FAIL {what}: the frame has {got!r}, the file gives {want!r}")
        print(f"ok   {what}: {want}")

    allowed = {float(v) for v in TICKS} | {576.0, 12.0}
    last = {}
    for a in ARMS:
        rows = d[a]
        idle = [r for r in rows if r[4] == 0]
        same(f"{a}: launch ids", len(rows), 256)
        same(f"{a}: ids without a tile", IDLE, f"{len(idle)} launch ids own no tile")
        same(f"{a}: their rows are empty from the first {WORK_OF_IDLE_US} µs to the end of the flag wait, past {EMPTY_TO_US} µs",
             all(w - s < WORK_OF_IDLE_US and f > EMPTY_TO_US for s, w, f, _, _ in idle), True)
        same(f"{a}: those ids are the first rows", [r[4] for r in rows[: len(idle)]], [0] * len(idle))
        same(f"{a}: start <= end of work <= end of flag wait <= end", all(s <= w <= f <= e for s, w, f, e, _ in rows), True)
        last[a] = max(w for _, w, _, _, _ in rows)
        same(f"{a}: last end of work", LAST[a], f"last end of work {last[a]:,.0f} µs")
        heavy = max(b for *_, b in rows)
        same(f"{a}: heaviest tiles", HEAVY[a], f"{sum(b == heavy for *_, b in rows)} tiles of {heavy} row blocks")
        same(f"{a}: the tiles of {heavy} row blocks are the last rows",
             {b for *_, b in rows[-sum(r[4] == heavy for r in rows):]}, {heavy})
        same(f"{a}: the call ends inside the axis", max(e for *_, e, _ in rows) <= T_MAX, True)
        allowed |= {float(len(rows)), float(len(idle)), round(last[a]), float(heavy), float(sum(b == heavy for *_, b in rows))}
    same("title", TITLE, f"One call, {len(d['before'])} launch ids: work, then the sum")
    same("the mark of the layout before", BEFORE, f"{last['before']:,.0f} before")
    same("rows", ROWS, f"{len(d['before'])} rows, sorted by end of work")
    same("caption", CAPTION,
         f"Rows dealt evenly: the last end of work moves from {last['before']:,.0f} to {last['after']:,.0f} µs.")
    return allowed, last


# Layout, shown px.
M = style.MARGIN
X0, PXU, T_MAX = M, 0.5, 1040  # x of time 0, px per µs, the end of the axis in µs
ROW = 0.5  # one launch id
PANEL = 256 * ROW
TOPS = [78, 78 + PANEL + 82]
H = TOPS[1] + PANEL + 24 + 30 + 44


class Checked(Canvas):
    allowed = set()

    def text(self, x, y, s, *a, **k):
        for v in re.findall(r"\d+(?:\.\d+)?", s.replace(",", "")):
            if float(v) not in self.allowed:
                sys.exit(f"FAIL a number in the frame that the file does not give: {v} in {s!r}")
        return Canvas.text(self, x, y, s, *a, **k)


def tx(t):
    return X0 + PXU * t


def panel(c, d, last, arm, top):
    rows = d[arm]
    c.text(M, top - 12, NAMES[arm], "label", "medium")
    for i, (s, w, f, e, _) in enumerate(rows):
        y = top + i * ROW
        c.rect(tx(s), y, PXU * (w - s), ROW, "work")
        c.rect(tx(f), y, PXU * (e - f), ROW, "partial")
    idle = sum(b == 0 for *_, b in rows)
    c.text(tx(0) + 8, top + idle * ROW / 2 - 1, IDLE, "label", "regular", "ink 2", "lm")
    if arm == ARMS[0]:
        x = tx(0) + 8 + c.text_width(IDLE) + 16
        assert x + c.text_width(EMPTY) < tx(EMPTY_TO_US), "the label is longer than the empty stretch"
        c.text(x, top + idle * ROW / 2 - 1, EMPTY, "label", "regular", "ink", "lm")
    c.text(tx(0) + 8, top + (idle + 256) * ROW / 2 - 1, WORK, "label", "medium", "ink", "lm")
    gx = tx(T_MAX) + 8  # the gutter: what the rows beside it are
    ys = top + int(0.45 * 256) * ROW  # the row whose end the label of the sum is joined to
    x = max(tx(rows[int(0.45 * 256)][3]), tx(last[ARMS[0]])) + 4  # right of the row's end and of the marks
    c.hrule(x, ys, gx + 4 - x, "ink 2")
    c.text(gx + 8, ys - 1, SUM, "label", "medium", "ink", "lm")
    heavy = int(HEAVY[arm].split()[0])
    c.vrule(gx, top + PANEL - heavy * ROW, heavy * ROW, "ink 2")
    c.text(gx + 8, top + PANEL - heavy * ROW / 2 - 1, HEAVY[arm], "label", "regular", "ink 2", "lm")
    if arm != ARMS[0]:
        c.vrule(tx(last[ARMS[0]]) - 1, top - 6, PANEL + 12, "rule", style.MARK)
        c.text(tx(last[ARMS[0]]) + 6, top - 12, BEFORE, "label", "regular", "ink 2", "ls")
    c.vrule(tx(last[arm]) - 1, top - 6, PANEL + 12, "ink", style.MARK)
    c.text(tx(last[arm]) - 6, top - 12, LAST[arm], "label", "regular", "ink", "rs")
    ya = top + PANEL + 6
    c.hrule(tx(0), ya, PXU * T_MAX + 1)
    for v in TICKS:
        c.vrule(tx(v), ya, 5)
        c.text(tx(v), ya + 18, f"{v:,}", "label", "regular", "ink 2", "ms")
    c.text(tx(TICKS[-1]) + c.text_width(f"{TICKS[-1]:,}") / 2 + 4, ya + 18, "µs", "label", "regular", "ink 2", "ls")


def draw(d, allowed, last):
    Checked.allowed = allowed
    c = Checked(H)
    c.text(M, 34, TITLE, "title", "semibold")
    for arm, top in zip(ARMS, TOPS):
        panel(c, d, last, arm, top)
    assert len(CAPTION) <= style.CAPTION_MAX, len(CAPTION)
    c.text(M, H - 44, CAPTION, "caption", "medium")
    c.text(M, H - 22, PROVENANCE, "provenance", "regular", "ink 2")
    return c


if __name__ == "__main__":
    d = load()
    c = draw(d, *check(d))
    out = os.path.normpath(os.path.join(style.HERE, "..", "fig", "launch-timeline.png"))
    quantize(c.im).convert("RGB").save(out, optimize=True)
    print(f"{out}: {os.path.getsize(out)} bytes, {c.im.size[0]} x {c.im.size[1]} px")
    if "--review" in sys.argv:
        c.im.save(os.path.join(sys.argv[sys.argv.index("--review") + 1], "launch-timeline_sheet.png"))
