"""This script draws matrix-slots.png, which shows the passes of one traced wavefront to scale, and one matrix
unit of each kernel over the same window of 16-tick slots.

    PYTHONPATH=. python3 docs/anim/matrix_slots.py [--review DIR]

Every number in the figure comes from data(), which reads the results/ directory.  check() recomputes the numbers
and stops on a difference.  Both files count ticks, and so does the figure, in which the strip is as long as its
ticks and the window is 216 slots.
"""

import csv
import os
import sys

import style
from engine import Canvas, quantize

RESULTS = os.path.join(style.HERE, "..", "..", "results")
SLOT = 16  # ticks a matrix instruction holds its matrix unit
WINDOW_IN = "inside the third gate and up pass"  # results/README.md says where Z-MoE's window lies; the files do not
WINDOW_PASS = 3

TITLE = "Passes of one wavefront and {room} slots of one matrix unit"
STRIP = "one Z-MoE wavefront from launch to end, drawn to scale in ticks"
SLOTS = "one matrix unit of each kernel over a window of {room} slots of {slot} ticks"
STARTS = "a matrix instruction starts in {n} of the {room} slots"
NONE = "no matrix instruction starts in the last {n} slots"
PROVENANCE = ("DeepSeek-V3's layer shape, 4,096 balanced tokens, system B. One traced launch per kernel. "
              "A traced launch is not a timing.")
FILL = {"launch": "neutral", "gate_up_pass": "work", "activation": "neutral", "hand_over": "neutral",
        "down_pass": "work 2", "slab_store": "partial", "flag_and_reduction": "partial"}
KERNEL_ROLE = {"zmoe": "work", "baseline_first_kernel": "baseline"}


def read(name):
    with open(os.path.join(RESULTS, name), newline="") as f:
        return list(csv.DictReader(f))


def about(v, step):
    """A tick count to the nearest step."""
    return f"{int(v / step + 0.5) * step:,}"


def data():
    seg = [dict(kind=r["kind"], a=int(r["start_tick"]), b=int(r["end_tick"]), ticks=int(r["ticks"]),
                n=int(r["pass"] or 0)) for r in read("passes_one_wavefront.csv")]
    by = {}
    for s in seg:
        by.setdefault(s["kind"], []).append(s)
    ticks = {k: [s["ticks"] for s in v] for k, v in by.items()}
    mean = {k: sum(v) / len(v) for k, v in ticks.items()}
    d = {"seg": seg, "by": by, "ticks": ticks, "mean": mean, "end": seg[-1]["b"], "slots": {}}
    for k in KERNEL_ROLE:
        rows = [r for r in read("mfma_slots.csv") if r["kernel"] == k]
        issues = sorted(int(r["issue_tick"]) for r in rows)
        window = int(rows[0]["window_ticks"])
        d["slots"][k] = {"issues": issues, "window": window, "room": window // SLOT,
                         "started": sorted({t // SLOT for t in issues}),  # the slots in which an instruction starts
                         "wavefronts": len({r["wavefront"] for r in rows})}
    z, b = d["slots"]["zmoe"], d["slots"]["baseline_first_kernel"]
    d["window_pass"] = [s for s in by["gate_up_pass"] if s["n"] == WINDOW_PASS][0]
    d["text"] = {
        "title": TITLE.format(room=z["room"]),
        "gate": f"{len(by['gate_up_pass'])} gate and up passes, about {about(mean['gate_up_pass'], 1000)} each",
        "down": f"{len(by['down_pass'])} down passes, about {about(mean['down_pass'], 1000)} each",
        "tail": f"flag and sum, {ticks['flag_and_reduction'][0]:,}",
        "activation": f"activation, {len(by['activation'])} gaps of about {about(mean['activation'], 100)}",
        "hand_over": f"hand-over, {ticks['hand_over'][0]:,}",
        "slab": f"slab store, {len(by['slab_store'])} gaps of {about(min(ticks['slab_store']), 1000)} to "
                f"{about(max(ticks['slab_store']), 1000)}",
        "window": f"the {z['room']} slots below lie in this pass",
        "slots": SLOTS.format(room=z["room"], slot=SLOT),
        "zmoe": [f"Z-MoE (inside gate and up pass {WINDOW_PASS})", STARTS.format(n=len(z["started"]), room=z["room"])],
        "baseline_first_kernel": [f"the baseline's first kernel ({b['wavefronts']} wavefronts)",
                                  STARTS.format(n=len(b["started"]), room=b["room"])],
        # the baseline's row is empty at its end: no instruction starts in the slots after its last one
        "none": NONE.format(n=b["room"] - 1 - b["started"][-1]),
    }
    return d


def check(d):
    """Check every number of the figure against the files it comes from."""
    seg, by, ticks, t = d["seg"], d["by"], d["ticks"], d["text"]
    assert len(seg) == 46 and all(x["b"] == y["a"] for x, y in zip(seg, seg[1:])) and seg[0]["a"] == 0
    assert all(s["ticks"] == s["b"] - s["a"] for s in seg)  # the columns of a segment agree
    counts = {k: len(v) for k, v in by.items()}
    assert counts == {"launch": 1, "gate_up_pass": 8, "activation": 7, "hand_over": 1, "down_pass": 14,
                      "slab_store": 14, "flag_and_reduction": 1}, counts
    assert [s["n"] for s in by["gate_up_pass"]] == list(range(1, 9))
    assert [s["n"] for s in by["down_pass"]] == list(range(1, 15))
    assert t["gate"] == "8 gate and up passes, about 240,000 each" and all(240000 <= v < 241500 for v in ticks["gate_up_pass"])
    assert t["down"] == "14 down passes, about 70,000 each" and all(69500 <= v < 76500 for v in ticks["down_pass"])
    assert abs(d["mean"]["down_pass"] - 70000) < 500 and abs(d["mean"]["gate_up_pass"] - 240000) < 500
    assert t["tail"] == "flag and sum, 358,672" and ticks["flag_and_reduction"] == [seg[-1]["b"] - seg[-1]["a"]]
    assert t["activation"] == "activation, 7 gaps of about 9,600" and all(9450 <= v < 9700 for v in ticks["activation"])
    assert t["hand_over"] == "hand-over, 21,720" and ticks["hand_over"] == [21720]
    assert t["slab"] == "slab store, 14 gaps of 19,000 to 27,000"
    assert all(18500 <= v < 27500 for v in ticks["slab_store"])
    assert STRIP.endswith("in ticks") and STRIP_TICKS[-1] < d["end"] == 3651604  # the unit of every number on the strip
    with open(os.path.join(RESULTS, "README.md"), encoding="utf-8") as f:
        readme = " ".join(f.read().split())
    # where the window lies: the file says nothing, the README names the pass, and the figure marks that whole pass
    assert "which in the Z-MoE trace lies " + WINDOW_IN in readme and "third" in WINDOW_IN and WINDOW_PASS == 3
    assert d["window_pass"]["n"] == WINDOW_PASS and "pass 3" in t["zmoe"][0] and "in this pass" in t["window"]
    for k, issued, waves in (("zmoe", 208, 1), ("baseline_first_kernel", 129, 2)):
        s = d["slots"][k]
        assert (s["window"], s["room"], s["wavefronts"]) == (3456, 216, waves) and s["window"] == s["room"] * SLOT, k
        assert 0 <= s["issues"][0] and s["issues"][-1] < s["window"] and len(s["issues"]) == issued
        assert min(y - x for x, y in zip(s["issues"], s["issues"][1:])) >= SLOT  # one instruction at a time
        assert len(s["started"]) == issued and s["started"][-1] < s["room"]  # so no slot has two starts
    z, b = d["slots"]["zmoe"], d["slots"]["baseline_first_kernel"]
    assert z["window"] == b["window"], "the two rows are drawn over one window of ticks"
    assert t["title"] == "Passes of one wavefront and 216 slots of one matrix unit"
    assert t["slots"] == "one matrix unit of each kernel over a window of 216 slots of 16 ticks"
    assert t["window"] == "the 216 slots below lie in this pass"
    assert t["zmoe"][1] == "a matrix instruction starts in 208 of the 216 slots"
    assert "2 wavefronts" in t["baseline_first_kernel"][0]
    assert t["baseline_first_kernel"][1] == "a matrix instruction starts in 129 of the 216 slots"
    # the baseline's empty end: its last instruction starts in slot 182 of 0 to 215, and none in the 33 after it
    assert t["none"] == "no matrix instruction starts in the last 33 slots"
    assert b["started"][-1] == 182 == b["issues"][-1] // SLOT and b["room"] - 1 - 182 == 33
    assert z["started"][-1] == z["room"] - 1  # Z-MoE's row is filled to its end
    assert SLOT_TICKS[-1] < z["room"]
    print("check: every number of matrix-slots agrees with results/")


# Layout, shown px.
H = 420
M = style.MARGIN
X0, W = M, 672
BAR_H = 22
STRIP_Y = 92
AXIS_Y = 166
ROW_Y = [250, 304]  # the two rows of slots
STRIP_TICKS = [0, 1000000, 2000000, 3000000]  # ticks from the wavefront's launch
SLOT_TICKS = [0, 50, 100, 150, 200]  # slots of the window; the axis ends where the window does


def draw(d):
    c = Canvas(H)
    t = d["text"]
    c.text(M, 34, t["title"], "title", "semibold")

    # The strip: every segment as long as its ticks; sweeps in the two blues, stores and the sum in aqua.
    def sx(tick):
        return X0 + W * tick / d["end"]

    c.text(M, 62, STRIP, "label", "medium")
    for s in d["seg"]:
        x0, x1 = sx(s["a"]), sx(s["b"])
        c.rect(x0, STRIP_Y, x1 - x0, BAR_H, FILL[s["kind"]])
    first = {k: v[0] for k, v in d["by"].items()}
    for key, kind in (("gate", "gate_up_pass"), ("down", "down_pass")):
        c.text(M if key == "gate" else sx(first[kind]["a"]), STRIP_Y - 8, t[key], "label", "regular", "ink 2")

    def leader(x, depth, s, anchor="ls", role="ink 2", top=2):
        x = round(x * 2) / 2
        c.vrule(x, STRIP_Y + BAR_H + top, depth + 2 - top, role)
        dx = 5 if anchor == "ls" else -4
        c.text(x + dx, STRIP_Y + BAR_H + 2 + depth, s, "label", "regular", role, anchor)

    def middle(s):
        return sx((s["a"] + s["b"]) / 2)

    leader(middle(first["activation"]), 38, t["activation"])
    leader(middle(first["hand_over"]), 38, t["hand_over"])
    leader(middle(first["slab_store"]), 20, t["slab"])
    leader(X0 + W - 6.5, 38, t["tail"], "rs")
    # The pass in which the window of the slots lies: a bracket under the whole pass, since the files give no tick.
    p = d["window_pass"]
    x0, x1 = round(sx(p["a"]) * 2) / 2, round(sx(p["b"]) * 2) / 2
    c.hrule(x0, STRIP_Y + BAR_H + 6, x1 - x0, "ink")
    for x in (x0, x1 - 1):
        c.vrule(x, STRIP_Y + BAR_H + 3, 4, "ink")
    leader((x0 + x1) / 2, 20, t["window"], role="ink", top=6)
    c.hrule(X0, AXIS_Y, W)
    for v in STRIP_TICKS:
        c.vrule(sx(v), AXIS_Y, 5)
        c.text(sx(v), AXIS_Y + 18, f"{v:,}", "label", "regular", "ink 2", "ms")
    c.text(sx(STRIP_TICKS[-1]) + c.text_width(f"{STRIP_TICKS[-1]:,}") / 2 + 4, AXIS_Y + 18, "ticks", "label", "regular", "ink 2")

    # The slots: a matrix instruction fills the 16 ticks from its start; an empty slot shows the track.
    c.text(M, 220, t["slots"], "label", "medium")
    for y, (k, role) in zip(ROW_Y, KERNEL_ROLE.items()):
        s = d["slots"][k]
        c.text(M, y - 8, t[k][0], "label", "regular", "ink 2")
        c.text(X0 + W, y - 8, t[k][1], "label", "regular", "ink", "rs")
        c.rect(X0, y, W, BAR_H, "hairline")
        for tick in s["issues"]:
            x0, x1 = X0 + W * tick / s["window"], X0 + W * min(tick + SLOT, s["window"]) / s["window"]
            c.rect(x0, y, x1 - x0 - 0.5, BAR_H, role)
    assert X0 + W - c.text_width(t["none"]) > M  # under the row, ending where the row ends
    c.text(X0 + W, ROW_Y[1] + BAR_H + 18, t["none"], "label", "regular", "ink 2", "rs")
    ya, room = ROW_Y[1] + BAR_H + 30, d["slots"]["zmoe"]["room"]
    c.hrule(X0, ya, W)
    for v in SLOT_TICKS:
        c.vrule(X0 + W * v / room, ya, 5)
        c.text(X0 + W * v / room, ya + 18, str(v), "label", "regular", "ink 2", "ms")
    c.vrule(X0 + W - 1, ya, 5)  # the end of the window
    x = X0 + W * SLOT_TICKS[-1] / room + c.text_width(str(SLOT_TICKS[-1])) / 2 + 4
    assert x + c.text_width("slots") <= X0 + W, "the unit of the axis runs past the window"
    c.text(x, ya + 18, "slots", "label", "regular", "ink 2")
    assert c.text_width(PROVENANCE, "provenance") <= style.WIDTH - 2 * M, "the provenance line is too long"
    c.text(M, H - 22, PROVENANCE, "provenance", "regular", "ink 2")
    return c


if __name__ == "__main__":
    review = sys.argv[sys.argv.index("--review") + 1] if "--review" in sys.argv else None
    d = data()
    check(d)
    im = quantize(draw(d).im).convert("RGB")
    out = os.path.normpath(os.path.join(style.HERE, "..", "fig", "matrix-slots.png"))
    im.save(out, optimize=True)
    print(f"{out}: {os.path.getsize(out)} bytes, {im.size[0]} x {im.size[1]} px")
    if review:
        im.save(os.path.join(review, "matrix-slots.png"))
