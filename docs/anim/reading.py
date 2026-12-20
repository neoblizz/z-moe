"""This script draws reading.gif, which shows how a row of the results for the default build on system A
becomes a dot, a tie or the letters n.c.

    PYTHONPATH=. python3 docs/anim/reading.py [--review DIR]

The axis, the rows and the marks are those of results.py, and the data is results/table_of_record.csv.
check() recomputes every number a frame carries and stops the script on a difference.
"""

import sys

import style

# Marks are anti-aliased on the surface and on the band: their steps join the palette.
style.TEXT_ON = style.TEXT_ON + [("work", "surface", 6), ("neutral", "surface", 6), ("neutral", "hairline", 4),
                                 ("work", "hairline", 4)]

import results as R  # noqa: E402
from engine import Timeline, ease, lerp  # noqa: E402

SYSTEM, VARIANT, POINT = "A", "default", "showcase"  # 4,096 balanced tokens: the last row of balanced
TITLE = "Time of the default build relative to the baseline on system A"
PROVENANCE = ("Measured by held timing on system A. Both kernels of a point are held in one run, "
              "and the ratios compare mean times.")
CAPTIONS = [
    "Z-MoE wins 15, ties 1 and loses 7 of 23. Two ratios are not counted.",
    "At one workload point, both kernels are timed in the same run.",
    "The ratio of the two times is one dot. Left of 1.00, Z-MoE is faster.",
    "A build timed against itself sets the band. A dot inside it is a tie.",
    "Every standard point is shown, whether Z-MoE wins or loses.",
    "A ratio marked n.c. is not counted.",
]
OWN_GROUP = "balanced"  # the group of POINT: its rows are named in every frame
LANES = ["the baseline", "Z-MoE"]
BARS_OF = "4,096 balanced tokens"
TIMES = ["2,701 µs", "2,198 µs"]
DIVISION = "2,198 / 2,701 = 0.814"
ITSELF = ["1.0001 against itself", "The band reaches twice as", "far from 1.00 as this ratio,", "and at least 0.01."]
NOT_COUNTED = ["m1536real", "m4096real"]  # the rows whose ratio is not counted: the letters n.c., no mark
WORDS = {2: "two"}


def cell(d, point):
    return d["cells"][point, SYSTEM, VARIANT]


def check(d):
    def same(what, got, want):
        if got != want:
            sys.exit(f"FAIL {what}: the frame has {got!r}, the table gives {want!r}")
        print(f"ok   {what}: {want}")

    allowed = R.check(d)
    c = cell(d, POINT)
    same("the point of the bars", BARS_OF, f"{c['tokens']:,} {OWN_GROUP} tokens")
    same("its group", [g for p, g, _ in d["points"] if p == POINT], [OWN_GROUP])
    same("times", TIMES, [f"{c['base']:,.0f} µs", f"{c['mean']:,.0f} µs"])
    same("division", DIVISION, f"{c['mean']:,.0f} / {c['base']:,.0f} = {c['ratio']:.3f}")
    same("the mean over the baseline's, to 3 places", f"{c['mean'] / c['base']:.3f}", f"{c['ratio']:.3f}")
    same("against itself", ITSELF,
         [f"{c['aa']:.4f} against itself", "The band reaches twice as", "far from 1.00 as this ratio,", f"and at least {R.BAND}."])
    same("the row's margin", c["margin"], max(R.BAND, 2 * abs(c["aa"] - 1)))
    same("margins of the drawn rows", {cell(d, p)["margin"] for p, _, _ in d["points"]}, {R.BAND})
    same("rows whose ratio is not counted", NOT_COUNTED,
         [p for p, _, _ in d["points"] if cell(d, p)["class"] == "not_counted"])
    same("those rows have no ratio and no time of the default", [(cell(d, p)["ratio"], cell(d, p)["mean"]) for p in NOT_COUNTED],
         [(None, None)] * len(NOT_COUNTED))
    w, t, n = R.counts(d, SYSTEM, VARIANT)
    same("every row is a win, a tie, a loss or not counted", w + t + n + len(NOT_COUNTED), len(d["points"]))
    same("caption of frame 0", CAPTIONS[0],
         f"Z-MoE wins {w}, ties {t} and loses {n} of {w + t + n}. {WORDS[len(NOT_COUNTED)].capitalize()} ratios are not counted.")
    same("caption of the last frame", CAPTIONS[-1], f"A ratio marked {R.NC} is not counted.")
    for k, v in d["cells"].items():  # a tie is gray and inside the band; every other mark is outside it
        if k[1:] == (SYSTEM, VARIANT) and v["ratio"] is not None and (abs(v["ratio"] - 1) <= R.BAND) != (v["class"] == "tie"):
            sys.exit(f"FAIL {k}: the band and the class disagree")
    return allowed | {c["base"] // 1, round(c["mean"]), round(c["ratio"], 3), c["aa"], R.BAND}


# Layout, shown px: the rows and the axis of results.py, with the first row higher.
TOP = 92
M = style.MARGIN
LANE_H, LANE_PITCH = 22, 28
BAR_PX = 200  # the baseline's time
BARS_ABOVE = 150  # the first bar's top above the point's row: clear of the rows of its group
SHRINK, OPEN = 8, 4  # frames


def frame(d, ys, bottom, caption, groups=(), bars=None, dot=False, division=False, band=0.0, itself=False):
    """Draw one frame.

    groups: the groups whose rows are drawn.  A row without a ratio has the letters n.c. at its right end.
    bars: how far the two bars of 4,096 balanced tokens are on their way into the dot of that point.  At 0
    they are at rest, with their times.
    dot: the dot of that point.
    division: the division beside the dot.
    band: half the band's width.
    itself: the default against itself."""
    c = R.Checked(bottom + 24 + 30 + 44)
    c.text(M, 34, TITLE, "title", "semibold")
    R.chart(c, d, ys, TOP, bottom, band=band, groups=set(groups) | {OWN_GROUP})
    me = cell(d, POINT)
    x1, y1 = R.rx(me["ratio"]), ys[POINT]
    if bars == 0:  # whose two times these are: the row the bars will fall into
        c.text(M, y1 - BARS_ABOVE - 10, BARS_OF, "label", "medium", "ink", "ls")
    if bars is not None:
        for i, (role, length) in enumerate((("baseline", BAR_PX), ("work", BAR_PX * me["mean"] / me["base"]))):
            y0 = y1 - BARS_ABOVE + i * LANE_PITCH
            if bars == 0:
                c.text(M, y0 + LANE_H / 2 - 1, LANES[i], "label", "regular", "ink 2", "lm")
                c.text(R.AX0 + length + 6, y0 + LANE_H / 2 - 1, TIMES[i], "label", "medium", "ink", "lm")
            u = ease(bars)
            c.rect(lerp(R.AX0, x1 - R.DOT / 2, u), lerp(y0, y1 - R.DOT / 2, u), lerp(length, R.DOT, u),
                   lerp(LANE_H, R.DOT, u), role)
    for p, g, _ in d["points"]:
        if g in groups or (p == POINT and dot):
            R.cell_marks(c, d, p, SYSTEM, ys[p], fast=False)
    if division:
        c.text(x1 + 12, y1 - 1, DIVISION, "label", "mono", "ink", "lm")
    if itself:
        c.vrule(R.rx(me["aa"]) - 1, y1 - 8, 16, "ink", style.MARK)
        for i, line in enumerate(ITSELF):
            assert R.rx(1 + R.BAND) + 10 + c.text_width(line) <= style.WIDTH - M, (line, "the note leaves the panel")
            c.text(R.rx(1 + R.BAND) + 10, y1 - 1 - 20 * (len(ITSELF) - 1 - i), line, "label", "regular", "ink" if i == 0 else "ink 2", "lm")
    assert len(caption) <= style.CAPTION_MAX, (len(caption), caption)
    c.text(M, c.h - 44, caption, "caption", "medium")
    assert c.text_width(PROVENANCE, "provenance") <= style.WIDTH - 2 * M, "the provenance line is too long"
    c.text(M, c.h - 22, PROVENANCE, "provenance", "regular", "ink 2")
    return c


def timeline(d):
    tl, cap = Timeline(), CAPTIONS
    ys, bottom = R.rows_y(d, TOP)
    every = list(R.GROUPS)

    def f(caption, **more):
        return frame(d, ys, bottom, caption, **more)

    tl.add(f(cap[0], groups=every, band=R.BAND), style.FIRST_HOLD_MS, "finished")
    tl.add(f(cap[1], bars=0), 2400, "two times")
    for i in range(1, SHRINK):
        tl.add(f(cap[1], bars=i / SHRINK), style.MOVE_MS, "one dot")
    tl.add(f(cap[2], dot=True, division=True), 2400, "one dot")
    for i in range(1, OPEN):
        tl.add(f(cap[2], dot=True, division=True, band=R.BAND * ease(i / OPEN)), style.MOVE_MS, "band")
    tl.add(f(cap[3], dot=True, band=R.BAND, itself=True), 2600, "band")
    for i in range(len(every)):
        tl.add(f(cap[4], groups=every[: i + 1], dot=True, band=R.BAND), 600, "all points")
    tl.add(f(cap[5], groups=every, band=R.BAND), style.LAST_HOLD_MS, "not counted")
    return tl


if __name__ == "__main__":
    d = R.load()
    R.Checked.allowed = check(d)
    review = sys.argv[sys.argv.index("--review") + 1] if "--review" in sys.argv else None
    timeline(d).publish("reading", review)
