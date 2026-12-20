"""bytes.png: the bytes a call moves between the L2 caches and memory, counted, for two builds and the baseline.

    PYTHONPATH=. python3 docs/anim/bytes.py [--review DIR]

Every number in the frame comes from results/bytes.csv; check() recomputes them and stops on a difference.
"""

import csv
import os
import re
import sys

import style
from engine import Canvas, quantize

CSV = os.path.join(style.HERE, "..", "..", "results", "bytes.csv")
SERIES = ["default", "fast_partials_only", "baseline"]  # top to bottom in a group
ROLE = {"default": "work", "fast_partials_only": "work 2", "baseline": "baseline"}
NAME = {
    "default": "default",
    "fast_partials_only": "half-size slabs: the fast variant of day 7",
    "baseline": "baseline",
}
PARTS = [  # (key in data, role, label, the point that carries the label)
    ("slabs", "partial", "slabs, stored and loaded back", "showcase"),
    ("again", "neutral", "x and h fetched again", "showcase"),
    ("second", "rule", "second tiles stream the weights again", "m576real"),
]

TITLE = "Counted bytes per call"
HEAD = ["default, x of the baseline's", "bytes", "time"]
AXIS = "MB per call"
TICKS = [0, 2500, 5000, 7500, 10000]
CAPTION = "{more} % more bytes where prefill loses, {top} % more where it wins."
PROVENANCE = ("Counted at the L2 caches, read plus written; parts computed. System B, day 7. "
              "Today's fast variant has no count.")
NC = "n.c."  # in place of a time ratio: the baseline's hold of that point is not counted
KEY = NC + "  not counted"
NOT_COUNTED = ["m1024bal"]  # the points without a time ratio


def point_name(p):
    """m576real -> 576 real tokens; the point's id is the source of its name."""
    if p == "showcase":
        return "4,096 balanced"  # the key showcase: 4,096 tokens with balanced routing
    n, kind = re.fullmatch(r"m(\d+)(dec|real|bal)", p).groups()
    n = f"{int(n):,}"
    return {"dec": f"{n}-token decode", "real": f"{n} real tokens", "bal": f"{n} balanced"}[kind]


def data():
    """Per point and series: counted MB and, for Z-MoE, the parts of it that the baseline does not move."""
    points, d = [], {}
    for r in csv.DictReader(open(CSV)):
        p, v = r["point"], r["variant"]
        if p not in d:
            points.append(p)
            d[p] = {}
        e = {"mb": float(r["counted_mb"])}
        if v != "baseline":
            beyond = float(r["read_minus_needed_read_mb"])
            e["slabs"] = float(r["partials_mb"])
            e["again"] = max(0.0, beyond)
            # Weights of second tiles are bytes needed by arithmetic: they are in the count where the
            # kernel read at least what it needs, and not known from this file where its L2 saved some.
            e["second"] = float(r["second_tile_weights_mb"]) if beyond >= 0 else 0.0
        e["us"] = float(r["call_us"]) if r["call_us"] else None  # empty: the time of a hold that is not counted
        d[p][v] = e
    for p in points:  # ratios from the counts and times themselves: the file's ratio columns have four digits
        base = d[p]["baseline"]
        for v, e in d[p].items():
            e["bytes"] = e["mb"] / base["mb"]
            e["time"] = e["us"] / base["us"] if base["us"] else None  # no ratio to a hold that is not counted
    timed = [p for p in points if not p.endswith("dec") and d[p]["default"]["time"] is not None]
    lost = [p for p in timed if d[p]["default"]["time"] > 1]
    won = [p for p in timed if d[p]["default"]["time"] < 1]
    more = sorted({round(100 * (d[p]["default"]["bytes"] - 1)) for p in lost})
    caption = CAPTION.format(more=more[0] if len(more) == 1 else f"{more[0]} to {more[-1]}",
                             top=round(100 * (d[won[0]]["default"]["bytes"] - 1)))
    return {"points": points, "at": d, "lost": lost, "won": won, "caption": caption}


def numbers(s):
    """The numbers a string shows; names that hold a digit are taken out first."""
    s = s.replace("DeepSeek-V3", "").replace("L2", "")
    return [float(v.replace(",", "")) for v in re.findall(r"\d[\d,]*(?:\.\d+)?", s)]


def check(d):
    """Recompute from the file's raw columns what the frame shows.  Returns the numbers a frame may hold."""
    raw = {(r["point"], r["variant"]): r for r in csv.DictReader(open(CSV))}
    allowed = set(TICKS) | {7.0}  # day 7
    for (p, v), r in raw.items():
        f = lambda k: float(r[k])
        base = raw[(p, "baseline")]
        e = d["at"][p][v]
        assert abs(f("read_mb") + f("write_mb") - e["mb"]) < 0.15, (p, v, "counted is not read plus written")
        allowed.add(float(round(e["mb"])))
        allowed |= set(numbers(point_name(p)))
        if v == "baseline":
            continue
        assert abs(f("counted_over_baseline") - e["bytes"]) < 6e-5, (p, v, "bytes over the baseline's")
        if p in NOT_COUNTED:  # the file has no time of the baseline and no time ratio there, and the frame has none
            assert e["time"] is None and r["time_over_baseline"] == "" == base["call_us"], (p, v, "a ratio that is not counted")
        else:
            assert abs(f("time_over_baseline") - e["time"]) < 6e-5, (p, v, "time over the baseline's")
        assert abs(100 * e["slabs"] / e["mb"] - f("partials_pct_of_counted")) < 0.02, (p, v, "slabs' share")
        assert e["slabs"] + e["again"] + e["second"] < e["mb"], (p, v, "the parts are inside the count")
        if v == "fast_partials_only":
            assert abs(2 * e["slabs"] - d["at"][p]["default"]["slabs"]) < 0.11, (p, "half-size slabs are half")
        else:
            allowed |= {round(e["bytes"], 3)} | ({round(e["time"], 3)} if e["time"] is not None else set())
    assert [p for p in d["points"] if raw[(p, "baseline")]["call_us"] == ""] == NOT_COUNTED and NC in KEY
    # a point without a time ratio is neither a loss nor a win here: the caption speaks of the other prefill points
    assert d["lost"] == ["m576real"] and d["won"] == ["showcase"], (d["lost"], d["won"])
    b = {p: float(raw[(p, "default")]["counted_mb"]) / float(raw[(p, "baseline")]["counted_mb"]) for p in d["lost"] + d["won"]}
    want = f"{b['m576real'] * 100 - 100:.0f} % more bytes"
    want += f" where prefill loses, {b['showcase'] * 100 - 100:.0f} % more where it wins."
    assert d["caption"] == want, (d["caption"], want)
    assert len(d["caption"]) <= style.CAPTION_MAX, len(d["caption"])
    return allowed | set(numbers(want))


# Layout, shown px.
M = style.MARGIN
X0, PX_MB = 150, 0.0355  # the bars start here; shown px per MB
BAR_H, PITCH, GAP, LINE = 10, 14, 10, 16  # a bar, bar to bar, group to group, a line of part labels over a group
Y0 = 92
COLS = [644, 700]  # right edges of the two columns of ratios


class Recording(Canvas):
    """A canvas that remembers its strings, for the check."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.strings = []

    def text(self, x, y, s, *a, **k):
        self.strings.append(s)
        super().text(x, y, s, *a, **k)


def layout(d):
    """Top of every group, and the height of the frame."""
    lines = [p for _, _, _, p in PARTS]
    tops, y = {}, Y0
    for i, p in enumerate(d["points"]):
        y += (0 if i == 0 else GAP) + LINE * lines.count(p)
        tops[p] = y
        y += PITCH * len(d["at"][p]) - (PITCH - BAR_H)
    return tops, y


def draw(d):
    tops, bottom = layout(d)
    H = bottom + 8 + 18 + 32 + 44
    c = Recording(H)
    c.text(M, 34, TITLE, "title", "semibold")
    c.text(COLS[1], 58, HEAD[0], "label", "medium", "ink", "rs")
    for x, s in zip(COLS, HEAD[1:]):
        c.text(x, 76, s, "label", "regular", "ink 2", "rs")
    named = set()
    for p in d["points"]:
        group = [v for v in SERIES if v in d["at"][p]]
        mid = tops[p] + (PITCH * len(group) - (PITCH - BAR_H)) / 2 - 1
        assert M + c.text_width(point_name(p)) <= X0 - 8, (p, "the row's name runs into its bars")
        c.text(M, mid, point_name(p), "label", "regular", "ink 2", "lm")
        z = d["at"][p]["default"]
        for x, v in zip(COLS, (z["bytes"], z["time"])):
            if v is None:  # the letters n.c. in the ink of secondary labels, where a ratio is not counted
                c.text(x, mid, NC, "label", "regular", "ink 2", "rm")
            else:
                c.text(x, mid, f"{v:.3f}", "label", "regular", "ink", "rm")
        for k, v in enumerate(group):
            e, y = d["at"][p][v], tops[p] + PITCH * k
            end = X0 + PX_MB * e["mb"]
            c.rect(X0, y, PX_MB * e["mb"], BAR_H, ROLE[v])
            x = end
            for key, role, label, at in reversed(PARTS if v != "baseline" else []):
                w = PX_MB * e[key]
                if w < 1:
                    continue
                x -= w
                c.rect(x, y, w, BAR_H, "surface")
                c.rect(x + 1, y, w - 1, BAR_H, role)
                if at == p and v == "default":  # the label over its part; a second label stands one line higher
                    up = LINE * sum(1 for q in PARTS[PARTS.index((key, role, label, at)) + 1:] if q[3] == p)
                    c.text(x + 1, y - 7 - up, label, "label", "regular", "ink 2", "ls")
                    if up:
                        c.vrule(x + 1, y - 3 - up, up + 1)
            s = f"{e['mb']:,.0f}"
            c.text(end + 6, y + BAR_H / 2 - 1, s, "label", "regular", "ink", "lm")
            if v not in named and (v != "default" or p == d["points"][0]):
                named.add(v)
                c.text(end + 14 + c.text_width(s), y + BAR_H / 2 - 1, NAME[v], "label", "regular", "ink 2", "lm")
    ya = bottom + 8
    c.hrule(X0, ya, PX_MB * TICKS[-1] + 1)
    for t in TICKS:
        c.vrule(X0 + PX_MB * t, ya, 5)
        c.text(X0 + PX_MB * t, ya + 18, f"{t:,}", "label", "regular", "ink 2", "ms")
    c.text(M, ya + 18, AXIS, "label", "regular", "ink 2", "ls")
    c.text(COLS[1], ya + 18, KEY, "label", "regular", "ink 2", "rs")  # under the column that holds the letters
    c.text(M, H - 44, d["caption"], "caption", "medium")
    assert c.text_width(PROVENANCE, "provenance") <= style.WIDTH - 2 * M, "the provenance line is too long"
    c.text(M, H - 22, PROVENANCE, "provenance", "regular", "ink 2")
    return c


def publish(c, name, review=None, level=9):
    """Write ../fig/<name>.png in the palette of style.py, deflated at the given level; with a review
    directory, a copy there."""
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
    publish(c, "bytes", review)
