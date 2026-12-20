"""This script draws grid-sweep.png, which shows call time against the number of workgroups launched, with one
small panel per workload point.

    PYTHONPATH=. python3 docs/anim/grid_sweep.py [--review DIR]

Every number in the frame comes from the rows of system B in results/grid_sweep.csv, and check() recomputes
them and stops on a difference.  The three rows of kind forced_one_workgroup_per_tile are another run with a
grid per draw and are not drawn.
"""

import csv
import math
import os
import re
import sys

import style
from engine import Canvas, quantize

CSV = os.path.join(style.HERE, "..", "..", "results", "grid_sweep.csv")
DEAD_ENDS = os.path.join(style.HERE, "..", "..", "results", "dead_ends.csv")  # says that every grid was correct
SYSTEM = "B"
BASELINE_KINDS = ["forced_baseline_first_kernel_grid", "forced_baseline_second_kernel_grid"]
LEFT_OUT = "forced_one_workgroup_per_tile"

TITLE = "Call time against grid size"
AXES = "Call time relative to its time at the kernel's own grid of {own}, against the number of workgroups launched"
X_TICKS = [256, 1024, 4096, 16384]  # the last has no label: the axis ends on the largest grid, which has one
Y_TICKS = [1, 2, 4, 8]  # the last is above every dot
KEY = [("dot", "time at one grid size"), ("line", "the baseline's time"),  # (mark, what it is), in one line
       ("stem", "the baseline's grids ({lo} to {hi} times its time)")]
TWICE = "own grid and forced grid at {own}"  # every panel has two dots at the first grid
OWN_KIND, FORCED_KINDS = "rule", ["forced", "forced_one_workgroup_per_unit"]
PROVENANCE = "Measured by held timing on system B, with one run per workload point. The output y was correct at every grid."


def point_name(p):
    if p == "showcase":
        return "4,096 balanced tokens"
    n, kind = re.fullmatch(r"m(\d+)(dec|real)", p).groups()
    return {"dec": f"{int(n):,}-token decode", "real": f"{int(n):,} real tokens"}[kind]


def data():
    """Per point, (grid, time over the time at the kernel's own grid, is a grid of the baseline) and the
    baseline's time on the same scale."""
    points, at = [], {}
    for r in csv.DictReader(open(CSV)):
        if r["system"] != SYSTEM or r["grid_kind"] == LEFT_OUT:
            continue
        if r["point"] not in at:
            points.append(r["point"])
            at[r["point"]] = {"rows": []}
        at[r["point"]]["rows"].append(r)
    worst = []
    for p in points:
        rows = at[p]["rows"]
        own = [r for r in rows if r["grid_kind"] == "rule"]
        assert len(own) == 1, p
        t0 = float(own[0]["mean_us"])
        at[p]["own"] = int(own[0]["grid"])
        at[p]["dots"] = [(int(r["grid"]), float(r["over_rule_grid_by_mean"]), r["grid_kind"] in BASELINE_KINDS) for r in rows]
        at[p]["baseline"] = float(own[0]["baseline_mean_us"]) / t0
        worst += [float(r["over_baseline_by_mean"]) for r in rows if r["grid_kind"] in BASELINE_KINDS]
    own = {at[p]["own"] for p in points}
    assert len(own) == 1, own
    return {"points": points, "at": at, "own": own.pop(), "largest": max(g for p in points for g, _, _ in at[p]["dots"]),
            "key": [(mark, words.format(lo=f"{min(worst):.2f}", hi=f"{max(worst):.2f}")) for mark, words in KEY]}


def numbers(s):
    s = s.replace("DeepSeek-V3", "")
    return [float(v.replace(",", "")) for v in re.findall(r"\d[\d,]*(?:\.\d+)?", s)]


def check(d):
    """Recompute from the file's times what the frame shows.  A time has one decimal, so a ratio of two
    may differ from the file's by their rounding.  Returns the numbers a frame may hold."""
    raw = [r for r in csv.DictReader(open(CSV)) if r["system"] == SYSTEM and r["grid_kind"] != LEFT_OUT]
    assert len({r["point"] for r in raw}) == len(d["points"]) == 8
    allowed = {float(v) for v in X_TICKS + Y_TICKS} | {float(d["own"])}
    over_base = []
    for r in raw:
        e = d["at"][r["point"]]
        t, t0, tb = float(r["mean_us"]), float(r["rule_grid_mean_us_same_run"]), float(r["baseline_mean_us"])
        assert r["rule_grid_mean_us_same_run"] == [q["mean_us"] for q in raw if q["point"] == r["point"] and q["grid_kind"] == "rule"][0]
        near = lambda a, b, den: abs(a - b) < 0.05 * (1 + b) / den + 6e-5
        dot = [y for g, y, _ in e["dots"] if g == int(r["grid"]) and near(y, t / t0, t0)]
        assert dot, (r["point"], r["grid"], "the dot is not the time over the time at the kernel's own grid")
        assert near(float(r["over_baseline_by_mean"]), t / tb, tb), (r, "time over the baseline's")
        assert near(e["baseline"], tb / t0, t0), (r["point"], "the baseline's time")
        assert int(r["grid"]) >= d["own"] and (r["grid_kind"] == "rule" or float(r["over_rule_grid_by_mean"]) > 1), (r, "not slower")
        if r["grid_kind"] in BASELINE_KINDS:
            assert int(r["grid"]) == int(r["baseline_" + r["grid_kind"][len("forced_baseline_"):]]), r
            over_base.append(float(r["over_baseline_by_mean"]))
        allowed |= set(numbers(point_name(r["point"])))
    assert len(over_base) == 2 * len(d["points"])
    want = f"the baseline's grids ({min(over_base):.2f} to {max(over_base):.2f} times its time)"
    assert d["key"][-1] == ("stem", want), (d["key"][-1], want)
    assert any("Correct at every grid" in v for r in csv.DictReader(open(DEAD_ENDS)) for v in r.values() if v), "a correct y"
    largest = max(int(r["grid"]) for r in raw)
    assert d["largest"] == largest == max(int(r["baseline_second_kernel_grid"]) for r in raw), "the axis ends on a grid of the baseline"
    assert d["own"] == min(int(r["grid"]) for r in raw)
    for p in d["points"]:  # the two dots at the first grid: the kernel's own grid, and a grid forced to that number
        first = sorted(r["grid_kind"] for r in raw if r["point"] == p and int(r["grid"]) == d["own"])
        assert len(first) == 2 and OWN_KIND in first and (set(first) - {OWN_KIND}) <= set(FORCED_KINDS), (p, first)
        top = max(v for _, v, _ in d["at"][p]["dots"])
        assert Y_MIN < min(v for _, v, _ in d["at"][p]["dots"]) and top < Y_TICKS[-1] < Y_MAX, (p, "a dot above the last gridline")
    allowed |= set(numbers(TWICE.format(own=d["own"])))
    return allowed | set(numbers(want)) | {float(largest)}


# Layout, shown px.
M = style.MARGIN
COLS, PW, GAP_X, X0 = 3, 202, 24, M + 26  # panels in a row, a panel's width, surface between two, the first panel
PX_OCT, Y_MIN, Y_MAX = 25, 0.35, 9.0  # shown px per doubling of the time; the range of a panel: room under the
# baseline's time for the label of the two dots in the first panel, and a gridline above the highest dot
PH = PX_OCT * math.log2(Y_MAX / Y_MIN)
Y0, ROW = 92, 154  # top of the first row of panels; row to row
DOT, STROKE = 5, 1.5
KEY_LINE, KEY_STEM, KEY_GAP = 16, 12, 24  # the key: a sample of the line, of a stem; surface between two entries


class Recording(Canvas):
    """A canvas that remembers its strings, for the check."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.strings = []

    def text(self, x, y, s, *a, **k):
        self.strings.append(s)
        super().text(x, y, s, *a, **k)


def draw(d):
    rows = -(-len(d["points"]) // COLS)
    H = Y0 + ROW * (rows - 1) + PH + 18 + 32 + 44
    c = Recording(int(round(H)))
    H = c.h
    c.text(M, 34, TITLE, "title", "semibold")
    assert c.text_width(AXES.format(own=d["own"])) <= style.WIDTH - 2 * M, "the line of the axes is too long"
    c.text(M, 58, AXES.format(own=d["own"]), "label", "regular", "ink 2")
    for i, p in enumerate(d["points"]):
        e = d["at"][p]
        left, top = X0 + (i % COLS) * (PW + GAP_X), Y0 + ROW * (i // COLS)
        x = lambda g: left + 4 + (PW - 8) * math.log2(g / d["own"]) / math.log2(d["largest"] / d["own"])
        y = lambda v: top + PH - PX_OCT * math.log2(v / Y_MIN)
        lowest = i + COLS >= len(d["points"])  # the last panel of its column carries the labels of the grids
        c.text(left, top - 6, point_name(p), "label", "medium")
        for t in Y_TICKS:
            c.hrule(left, y(t), PW, "hairline")
            if i % COLS == 0:
                c.text(left - 8, y(t) - 1, str(t), "label", "regular", "ink 2", "rm")
        c.hrule(left, top + PH, PW)
        for t in X_TICKS:
            c.vrule(x(t), top + PH, 5)
            if lowest and t != X_TICKS[-1]:
                c.text(x(t), top + PH + 18, f"{t:,}", "label", "regular", "ink 2", "ms")
        c.vrule(x(d["largest"]), top + PH, 5)
        if lowest:
            c.text(left + PW, top + PH + 18, f"{d['largest']:,}", "label", "regular", "ink 2", "rs")
        yb = y(e["baseline"])
        c.hrule(left, yb - STROKE / 2, PW, "baseline", STROKE)
        for g, v, base in e["dots"]:
            if base:
                c.vrule(x(g) - STROKE / 2, y(v), yb - y(v), "baseline", STROKE)
        for g, v, base in e["dots"]:
            c.rect(x(g) - DOT / 2, y(v) - DOT / 2, DOT, DOT, "work")
        if i == 0:
            twice = TWICE.format(own=d["own"])
            assert c.text_width(twice) <= PW and yb + 29 + 8 <= top + PH, "the label of the two dots does not fit"
            c.text(left, yb + 29, twice, "label", "regular", "ink 2", "lm")
    kx, ky = M, H - 44  # the key, in one line: a mark, then what it is
    for mark, words in d["key"]:
        if mark == "dot":
            c.rect(kx, ky - 5 - DOT / 2, DOT, DOT, "work")
            kx += DOT + 6
        elif mark == "line":
            c.hrule(kx, ky - 5 - STROKE / 2, KEY_LINE, "baseline", STROKE)
            kx += KEY_LINE + 6
        else:
            assert mark == "stem", mark
            c.vrule(kx, ky - 5 - KEY_STEM / 2, KEY_STEM, "baseline", STROKE)
            kx += STROKE + 6
        c.text(kx, ky, words, "label", "regular", "ink 2")
        kx += c.text_width(words) + KEY_GAP
    assert kx - KEY_GAP <= style.WIDTH - M, "the key is longer than the panel"
    assert c.text_width(PROVENANCE, "provenance") <= style.WIDTH - 2 * M, "the provenance line is too long"
    c.text(M, H - 22, PROVENANCE, "provenance", "regular", "ink 2")
    return c


def publish(c, name, review=None, level=9):
    """Write ../fig/<name>.png in the palette of style.py, deflated at the given level.  With a
    review directory, also write a copy there."""
    path = os.path.normpath(os.path.join(style.HERE, "..", "fig", name + ".png"))
    im = quantize(c.im).convert("RGB")
    im.save(path, compress_level=level)
    print(f"{path}: {os.path.getsize(path)} bytes, {im.size[0]} x {im.size[1]} px")
    if review:
        im.save(os.path.join(review, name.replace("-", "_") + "_f000.png"))


if __name__ == "__main__":
    review = sys.argv[sys.argv.index("--review") + 1] if "--review" in sys.argv else None
    d = data()
    allowed = check(d)
    c = draw(d)
    stray = sorted({v for s in c.strings for v in numbers(s)} - allowed)
    assert not stray, f"numbers in the frame that the file does not give: {stray}"
    publish(c, "grid-sweep", review)
