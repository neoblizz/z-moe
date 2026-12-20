"""This script draws results.png, which shows every standard point as Z-MoE's time over the baseline's,
on both systems.

    PYTHONPATH=. python3 docs/anim/results.py [--review DIR]

The data is results/table_of_record.csv and the rule of results/summarize.py.  check() recomputes every
number a frame carries and stops the script on a difference.  reading.py draws on the same axis and rows.
"""

import csv
import os
import re
import sys

from PIL import Image, ImageDraw

import style
from engine import Canvas, px, rgb

RESULTS = os.path.join(style.HERE, "..", "..", "results")
sys.path.insert(0, RESULTS)
import summarize  # noqa: E402  the rule for win, tie and loss; a row that is not counted has no ratio

TITLE = "Time relative to the baseline at the 25 standard points"
COUNTS = {
    "default": "default build (15 wins, 1 tie, 7 losses of 23 on system A; 14, 2, 6 of 22 on system B)",
    "fast": "fast variant (17 wins, 1 tie, 7 losses of 25 on system A; 17, 1, 6 of 24 on system B)",
}
AXIS = "time / baseline's time"
PROVENANCE = ("Measured by held timing on systems A and B. All kernels of a point are held in one run, "
              "and the ratios compare mean times.")
NC = "n.c."  # a ratio that is not counted: no mark, and these letters at the right end of its line
KEY = [("dot", "work", "system A (upper line)"), ("diamond", "work", "system B (lower line)"),
       ("dot", "neutral", "tie (inside the gray band)"), (NC, "ink 2", "not counted")]
NC_LINES = [("m1536real", "A"), ("m1536real", "B"), ("m4096real", "A"), ("m4096real", "B"), ("m1024bal", "B")]
NOTE = ["Below 27 tokens the fast variant runs", "the default build, so a line has one mark."]
GROUPS = {"real_prefill": "real prefill", "real_decode": "real decode", "uniform": "uniform", "balanced": "balanced"}
SAME_BUILD_BELOW = 27  # tokens: results/README.md, the note on table_of_record.csv
LO, HI, TICKS = 0.75, 1.15, [0.75, 0.80, 0.85, 0.90, 0.95, 1.00, 1.05, 1.10, 1.15]
BAND = 0.01  # the least margin of a tie


def load():
    """The standard points in synchronized mode (groups in the table's order, rows by tokens) and cells.
    The key showcase is 4,096 tokens with balanced routing, the fourth row of the group balanced."""
    rows = [r for r in csv.DictReader(open(os.path.join(RESULTS, "table_of_record.csv"), newline=""))
            if r["mode"] == "sync" and r["standard_point"] == "1"]
    points, cells = [], {}

    def value(v):  # a cell of the table is empty where a hold is not counted
        return float(v) if v else None

    for r in rows:
        if r["point"] not in [p for p, _, _ in points]:
            points.append((r["point"], r["routing"], int(r["tokens"])))
        cells[r["point"], r["system"], r["variant"]] = {
            "ratio": value(r["ratio_by_mean"]), "class": summarize.classify(r), "stored": r["class"],
            "mean": value(r["mean_us"]), "base": value(r["baseline_mean_us"]), "margin": float(r["margin"]),
            "aa": value(r["aa_by_mean"]), "tokens": int(r["tokens"]), "hold": r["not_counted_hold"],
        }
    points.sort(key=lambda p: (list(GROUPS).index(p[1]), p[2]))
    return {"points": points, "cells": cells}


def line_cells(d, point, system, fast=True):
    """One system's line of a point as (role, cell), with the fast variant first where it is another build
    and then the default."""
    out = [(role, d["cells"][point, system, variant]) for variant, role in (("fast", "partial"), ("default", "work"))]
    return out if fast and out[0][1]["tokens"] >= SAME_BUILD_BELOW else out[1:]


def counts(d, system, variant):
    c = [d["cells"][p, system, variant]["class"] for p, _, _ in d["points"]]
    return [c.count(k) for k in ("win", "tie", "loss")]


def check(d):
    """Check every number of the frame against the table and stop on a difference."""
    def same(what, got, want):
        if got != want:
            sys.exit(f"FAIL {what}: the frame has {got!r}, the table gives {want!r}")
        print(f"ok   {what}: {want}")

    pts, cells = d["points"], d["cells"]
    same("standard points", len(pts), 25)
    same("groups in the table's order", list(dict.fromkeys(g for _, g, _ in pts)), list(GROUPS))
    same("the rows of balanced, by tokens", [(p, t) for p, g, t in pts if g == "balanced"],
         [("m256bal", 256), ("m1024bal", 1024), ("m2048bal", 2048), ("showcase", 4096)])
    same("cells", len(cells), 100)
    for key, c in cells.items():
        if c["class"] != c["stored"]:
            sys.exit(f"FAIL {key}: class {c['class']} / {c['stored']}")
        if c["class"] == "not_counted":  # no ratio, and no time of the hold that is not counted
            if c["ratio"] is not None or {"own": c["mean"], "baseline": c["base"]}[c["hold"]] is not None:
                sys.exit(f"FAIL {key}: a ratio or a time of a hold that is not counted")
            continue
        if c["hold"] or abs(c["ratio"] - c["mean"] / c["base"]) > 0.0015:
            sys.exit(f"FAIL {key}: hold {c['hold']!r}, ratio {c['ratio']} / {c['mean'] / c['base']:.4f}")
        if not LO <= c["ratio"] <= HI or c["margin"] < BAND:
            sys.exit(f"FAIL {key}: ratio {c['ratio']} off the axis, or margin {c['margin']} below the band")
    same("ratios that are not counted", sum(c["class"] == "not_counted" for c in cells.values()), 6)
    same("lines with the letters n.c.", [(p, s) for p, _, _ in pts for s in "AB"
                                         if any(c["class"] == "not_counted" for _, c in line_cells(d, p, s))], NC_LINES)
    for variant, name in (("default", "default build"), ("fast", "fast variant")):
        (w, t, n), (w2, t2, n2) = counts(d, "A", variant), counts(d, "B", variant)
        same(f"counts, {variant}", COUNTS[variant],
             f"{name} ({w} wins, {t} tie, {n} losses of {w + t + n} on system A; {w2}, {t2}, {n2} of {w2 + t2 + n2} on system B)")
    lost = sorted({c["tokens"] for c in cells.values() if c["class"] == "loss"})
    same("tokens of the losses, least and most", (16, 1024), (lost[0], lost[-1]))
    same("title", TITLE, f"Time relative to the baseline at the {len(pts)} standard points")
    small = [k for k, c in cells.items() if k[2] == "fast" and c["tokens"] < SAME_BUILD_BELOW
             and abs(c["ratio"] - cells[k[0], k[1], "default"]["ratio"]) > 0.0025]  # 3 px of the axis
    same("points below 27 tokens where fast is more than 0.0025 from default", small, [])
    allowed = {float(v) for v in TICKS} | {float(t) for _, _, t in pts} | {25, SAME_BUILD_BELOW, 3}
    allowed |= {float(v) for s in COUNTS.values() for v in re.findall(r"\d+", s)}
    return allowed


# Layout, shown px.  reading.py uses the same rows and the same axis.
M = style.MARGIN
TOK_X, AX0, AX1 = 186, 200, 680  # right edge of the token counts; x of 0.75 and of 1.15
ROW, GAP, SUB = 20, 12, 4.5  # row pitch, space between groups, a system's line above or below the row's middle
DOT = 8  # a mark, across
KEY_Y, KEY_GAP = 99, 24  # the baseline of the key, under the two lines of counts; surface between two of its entries
TOP = 144  # y of the first row
NC_SUB = 6  # the letters n.c. of a system's line stand this far from the row's middle, so that two of them are clear


def rx(ratio):
    return AX0 + (AX1 - AX0) * (ratio - LO) / (HI - LO)


def rows_y(d, top):
    """The middle of every point's row, and the bottom of the last row."""
    y, out, last = top, {}, None
    for p, g, _ in d["points"]:
        y += GAP if last not in (None, g) else 0
        out[p], last = y + ROW / 2, g
        y += ROW
    return out, y


_masks = {}


def stamp(c, x, y, shape, role, size=DOT):
    """An anti-aliased mark of the chart, dot or diamond, centered on x, y."""
    key = (shape, size)
    if key not in _masks:
        k, n = 8, px(size) + 4
        m = Image.new("L", (n * k, n * k), 0)
        dr = ImageDraw.Draw(m)
        h, r = n * k / 2, px(size) * k / 2
        if shape == "dot":
            dr.ellipse([h - r, h - r, h + r, h + r], fill=255)
        else:
            assert shape == "diamond", shape
            r *= 1.2
            dr.polygon([(h - r, h), (h, h - r), (h + r, h), (h, h + r)], fill=255)
        _masks[key] = m.resize((n, n), Image.LANCZOS)
    m = _masks[key]
    c.im.paste(rgb(role), (int(round(x * style.SCALE)) - m.width // 2, int(round(y * style.SCALE)) - m.height // 2), m)


class Checked(Canvas):
    """A canvas that stops the script when a string carries a number the check did not allow."""

    allowed = set()

    def text(self, x, y, s, *a, **k):
        for v in re.findall(r"\d+(?:\.\d+)?", s.replace(",", "")):
            if float(v) not in self.allowed:
                sys.exit(f"FAIL a number in the frame that the table does not give: {v} in {s!r}")
        return Canvas.text(self, x, y, s, *a, **k)


def chart(c, d, ys, top, bottom, band=BAND, groups=GROUPS):
    """Draw the rows and the axis with the group names, the token counts, the band of a tie, the rule at
    1.00 and the ticks.

    band: half the band's width as a ratio.
    groups: the groups whose rows are named."""
    if band:
        c.rect(rx(1 - band), top - 4, rx(1 + band) - rx(1 - band), bottom - top + 10, "hairline")
    c.vrule(rx(1.0), top - 4, bottom - top + 10, "ink 2")
    c.text(TOK_X, top - 12, "tokens", "label", "regular", "ink 2", "rs")
    c.text(rx(1.0) - 10, top - 12, "Z-MoE faster", "label", "medium", "ink", "rs")
    c.text(rx(1.0) + 10, top - 12, "baseline faster", "label", "medium", "ink", "ls")
    last = None
    for p, g, tokens in d["points"]:
        if g in groups and g != last:
            c.text(M, ys[p] - 1, GROUPS[g], "label", "medium", "ink", "lm")
        if g in groups:
            c.text(TOK_X, ys[p] - 1, f"{tokens:,}", "label", "regular", "ink 2", "rm")
        last = g
    c.hrule(AX0, bottom + 6, AX1 - AX0 + 1)
    for v in TICKS:
        c.vrule(rx(v), bottom + 6, 5)
        c.text(rx(v), bottom + 24, f"{v:.2f}", "label", "regular", "ink" if v == 1 else "ink 2", "ms")
    assert M + c.text_width(AXIS) + 8 <= rx(TICKS[0]) - c.text_width(f"{TICKS[0]:.2f}") / 2, "the axis label runs into the first tick"
    c.text(M, bottom + 24, AXIS, "label", "regular", "ink 2", "ls")


def cell_marks(c, d, point, system, y, fast=True, letters_y=None):
    """One system's marks of one point, with the fast variant joined to the default where it is another build.
    A ratio that is not counted has no mark.  Instead the letters n.c. stand at the right end of the line, where
    the axis ends, in the ink of secondary labels, with their middle on letters_y (by default on the line)."""
    shape = "dot" if system == "A" else "diamond"
    cells = line_cells(d, point, system, fast)
    drawn = [(rx(cell["ratio"]), "neutral" if cell["class"] == "tie" else role)
             for role, cell in cells if cell["class"] != "not_counted"]
    if len(drawn) == 2:
        x0, x1 = sorted(x for x, _ in drawn)
        c.rect(x0, y - 0.5, x1 - x0, 1, "rule")
    for x, role in drawn:
        stamp(c, x, y, shape, role)
    if len(drawn) < len(cells):
        c.text(AX1, (y if letters_y is None else letters_y) - 1, NC, "label", "regular", "ink 2", "rm")


def draw(d, allowed):
    top = TOP
    ys, bottom = rows_y(d, top)
    height = bottom + 24 + 30 + 22
    Checked.allowed = allowed
    c = Checked(height)
    c.text(M, 34, TITLE, "title", "semibold")
    for i, (variant, role) in enumerate((("default", "work"), ("fast", "partial"))):
        stamp(c, M + 4, 54 + 20 * i, "dot", role)
        c.text(M + 16, 59 + 20 * i, COUNTS[variant], "label", "regular", "ink")
    x = M
    for shape, role, words in KEY:  # the key, in one line: a mark or the letters, then what they say
        if shape == NC:
            c.text(x, KEY_Y, NC, "label", "regular", role)
            x += c.text_width(NC) + 8
        else:
            stamp(c, x + DOT / 2, KEY_Y - 5, shape, role)
            x += DOT + 8
        c.text(x, KEY_Y, words, "label", "regular", "ink 2")
        x += c.text_width(words) + KEY_GAP
    assert x - KEY_GAP <= style.WIDTH - M, "the key is longer than the panel"
    chart(c, d, ys, top, bottom)
    for p, _, _ in d["points"]:
        for system, side in (("A", -1), ("B", 1)):
            cell_marks(c, d, p, system, ys[p] + side * SUB, letters_y=ys[p] + side * NC_SUB)
    for line, p in zip(NOTE, ("m16dec", "m64dec")):
        assert rx(LO) + 8 + c.text_width(line) <= rx(1 - BAND) - 8, "the note runs into the band"
        c.text(rx(LO) + 8, ys[p] - 1, line, "label", "regular", "ink 2", "lm")
    assert c.text_width(PROVENANCE, "provenance") <= style.WIDTH - 2 * M, "the provenance line is too long"
    c.text(M, height - 22, PROVENANCE, "provenance", "regular", "ink 2")
    return c


if __name__ == "__main__":
    d = load()
    c = draw(d, check(d))
    out = os.path.normpath(os.path.join(style.HERE, "..", "fig", "results.png"))
    c.im.save(out, optimize=True)  # anti-aliased marks: not quantized
    print(f"{out}: {os.path.getsize(out)} bytes, {c.im.size[0]} x {c.im.size[1]} px")
    if "--review" in sys.argv:
        c.im.save(os.path.join(sys.argv[sys.argv.index("--review") + 1], "results_sheet.png"))
