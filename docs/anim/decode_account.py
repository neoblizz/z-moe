"""decode-account.png: the gap to the baseline at decode, split into the seven terms that add up to it.

    PYTHONPATH=. python3 docs/anim/decode_account.py [--review DIR]

Every number in the frame comes from results/decode_account.csv; check() recomputes them and stops on a difference.
"""

import csv
import os
import re
import sys

import style
from engine import Canvas, quantize

CSV = os.path.join(style.HERE, "..", "..", "results", "decode_account.csv")
TERMS = [  # (term in the file, its name in the frame), in the order of the account
    ("tail", "tail: device not full"),
    ("start", "start: launch ramp, plan"),
    ("extra_bytes", "extra bytes: slabs, x"),
    ("gate_up_while_full", "gate and up, device full"),
    ("down_while_full", "down, device full"),
    ("flag_wait_and_sums", "flag wait and sums"),
    ("remainder", "remainder: launch, sync"),
]
GAP_NAME = "gap to the baseline"
TITLE = "Decode: the gap to the baseline, term by term"
AXIS = "µs of the held call"
CAPTION = "The tail is the largest term of the gap at {a} and {b} tokens."
PROVENANCE = ("System B. Gap measured, held. Terms computed from stamped and counted runs, "
              "as shares carried into the held call.")
TICK = 25  # µs between two ticks


def tokens(p):
    return int(re.fullmatch(r"m(\d+)dec", p).group(1))


def data():
    """Per point: the terms in order, the bars of the waterfall as (from, to), and the measured gap."""
    points, at = [], {}
    for r in csv.DictReader(open(CSV)):
        if r["point"] not in at:
            points.append(r["point"])
            at[r["point"]] = {}
        at[r["point"]][r["term"]] = float(r["us"])
    out = {"points": points, "at": {}}
    for p in points:
        x, bars = 0.0, []
        for term, _ in TERMS:
            bars.append((x, x + at[p][term]))
            x += at[p][term]
        out["at"][p] = {"terms": [at[p][t] for t, _ in TERMS], "bars": bars, "gap": at[p]["gap"],
                        "wins": at[p]["gap"] < 0}
    lost = [p for p in points if not out["at"][p]["wins"]]
    out["caption"] = CAPTION.format(a=tokens(lost[0]), b=tokens(lost[1]))
    return out


def signed(v):
    return f"{v:+.1f}".replace("-", "−")


def numbers(s):
    return [float(v.replace("−", "-")) for v in re.findall(r"[+−]?\d+(?:\.\d+)?", s)]


def check(d):
    """Recompute from the file what the frame shows.  Returns the numbers a frame may hold."""
    raw = {(r["point"], r["term"]): r for r in csv.DictReader(open(CSV))}
    us = lambda p, t: float(raw[(p, t)]["us"])
    allowed = set()
    for p in d["points"]:
        terms = [us(p, t) for t, _ in TERMS]
        assert all(raw[(p, t)]["kind"] == "computed" for t, _ in TERMS) and raw[(p, "gap")]["kind"] == "measured"
        assert abs(sum(terms) - us(p, "gap")) < 0.05, (p, "the terms do not add up to the gap", sum(terms))
        assert abs(us(p, "held_default_us") - us(p, "held_baseline_us") - us(p, "gap")) < 0.051, (p, "gap is not the held difference")
        e = d["at"][p]
        assert e["terms"] == terms and e["gap"] == us(p, "gap"), (p, "the frame's terms are not the file's")
        assert all(abs(b - a - t) < 1e-9 for (a, b), t in zip(e["bars"], terms)), (p, "a bar is not its term")
        assert all(abs(e["bars"][i][1] - e["bars"][i + 1][0]) < 1e-9 for i in range(len(terms) - 1)), (p, "a bar does not start where the last ended")
        assert e["bars"][0][0] == 0 and abs(e["bars"][-1][1] - e["gap"]) < 0.05, (p, "the bars do not run from zero to the gap")
        allowed |= {float(signed(v).replace("−", "-")) for v in terms + [us(p, "gap")]} | {float(tokens(p))}
        lo = min(min(b) for b in d["at"][p]["bars"])
        hi = max(max(b) for b in d["at"][p]["bars"])
        allowed |= {float(t) for t in range(-10 * TICK, 10 * TICK, TICK) if lo - TICK < t < hi + TICK}
    lost = [p for p in d["points"] if us(p, "gap") > 0]
    assert [tokens(p) for p in lost] == [16, 64] and all(us(p, "tail") == max(us(p, t) for t, _ in TERMS) for p in lost)
    assert d["caption"] == "The tail is the largest term of the gap at 16 and 64 tokens.", d["caption"]
    assert len(d["caption"]) <= style.CAPTION_MAX
    return allowed


# Layout, shown px.
M = style.MARGIN
PX_US = 1.8  # shown px per µs, the same in the three panels
X0, PANEL_GAP = 196, 26  # left edge of the first panel; surface between two panels
Y0, BAR_H, PITCH = 86, 14, 22
H = Y0 + PITCH * (len(TERMS) + 1) + 6 + 18 + 32 + 44


class Recording(Canvas):
    """A canvas that remembers its strings, for the check."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.strings = []

    def text(self, x, y, s, *a, **k):
        self.strings.append(s)
        super().text(x, y, s, *a, **k)


def head(d, p):
    return f"{tokens(p)} tokens" + (", which Z-MoE wins" if d["at"][p]["wins"] else "")


def draw(d):
    c = Recording(H)
    c.text(M, 34, TITLE, "title", "semibold")
    for i, (_, name) in enumerate(TERMS):
        c.text(M, Y0 + PITCH * i + BAR_H / 2 - 1, name, "label", "regular", "ink 2", "lm")
    yg = Y0 + PITCH * len(TERMS)
    c.text(M, yg + BAR_H / 2 - 1, GAP_NAME, "label", "medium", "ink", "lm")
    ya = yg + PITCH + 2
    c.text(M, ya + 18, AXIS, "label", "regular", "ink 2", "ls")
    left = X0
    for p in d["points"]:
        e = d["at"][p]
        lo = min(min(b) for b in e["bars"] + [(0, 0)])
        hi = max(max(b) for b in e["bars"])
        zero = left - PX_US * lo
        x = lambda v: zero + PX_US * v
        c.text(left, Y0 - 16, head(d, p), "label", "medium")
        c.vrule(x(0), Y0 - 6, ya - Y0 + 6)
        right = 0
        for i, (a, b) in enumerate(e["bars"]):
            y = Y0 + PITCH * i
            c.rect(x(min(a, b)), y, max(1, PX_US * abs(b - a)), BAR_H, "work" if b >= a else "work 2")
            c.vrule(x(b) - (1 if b > a else 0), y + BAR_H, PITCH - BAR_H)
            s = signed(b - a)
            c.text(x(max(a, b)) + 5, y + BAR_H / 2 - 1, s, "label", "regular", "ink", "lm")
            right = max(right, x(max(a, b)) + 5 + c.text_width(s))
        c.vrule(x(e["gap"]) - 1, yg - 3, BAR_H + 6, "ink", style.MARK)
        s = signed(e["gap"])
        c.text(x(e["gap"]) + 6, yg + BAR_H / 2 - 1, s, "label", "medium", "ink", "lm")
        right = max(right, x(e["gap"]) + 6 + c.text_width(s, "label", "medium"), left + c.text_width(head(d, p), "label", "medium"))
        ticks = [t for t in range(-10 * TICK, 10 * TICK, TICK) if lo - 1 <= t <= hi + 1]
        c.hrule(x(lo), ya, PX_US * (hi - lo) + 1)
        for t in ticks:
            c.vrule(x(t), ya, 5)
            c.text(x(t), ya + 18, str(t).replace("-", "−"), "label", "regular", "ink 2", "ms")
        left = right + PANEL_GAP
    assert left - PANEL_GAP <= style.WIDTH - M, f"the panels end at {left - PANEL_GAP}"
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
    publish(c, "decode-account", review)
