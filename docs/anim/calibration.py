"""calibration.png: what a thread trace draws as STALL next to what the matrix unit does, for four kernels.

    PYTHONPATH=. python3 docs/anim/calibration.py [--review DIR]

Every number in the frame comes from results/trace_calibration.csv; check() recomputes them and stops on a
difference.
"""

import csv
import os
import re
import sys

import style

style.TEXT_ON.append(("ink", "neutral", 8))  # a series name stands on the grey bar; engine.palette() reads this list

from engine import Canvas, quantize  # noqa: E402

CSV = os.path.join(style.HERE, "..", "..", "results", "trace_calibration.csv")
STREAMS = [  # (stream in the file, its two lines in the frame)
    ("calibration_k1_matrix_instructions_only", "K1", "matrix instructions only"),
    ("calibration_k2_sweep_mix_operands_hot", "K2", "the sweeps' mix, operands hot"),
    ("calibration_k3_sweep_mix_weight_stream", "K3", "the same mix, weight stream"),
    ("zmoe_sweeps", "Z-MoE", "sweeps, 4,096 balanced tokens"),
]
SERIES = [("busy", "work", "matrix unit busy"), ("stall", "neutral", "drawn as STALL")]
TITLE = "What a trace draws, and what the matrix unit does"
AXIS = "% of the wavefronts' ticks"
TICKS = [0, 25, 50, 75, 100]
CAPTION = "Nothing but matrix instructions: {busy} % busy, drawn {stall} % STALL."
PROVENANCE = "Thread traces of one recipe, system B, measured. Three calibration kernels. A traced launch is not a timing."


def pct(v):
    return f"{v:.2f}"


def data():
    rows = {r["stream"]: r for r in csv.DictReader(open(CSV))}
    out = []
    for stream, name, what in STREAMS:
        r = rows[stream]
        out.append({"stream": stream, "name": name, "what": what,
                    "busy": float(r["matrix_unit_busy_pct_of_wavefront_lifetime"]), "stall": float(r["stall_pct"])})
    k1 = out[0]
    return {"rows": out, "caption": CAPTION.format(busy=pct(k1["busy"]), stall=pct(k1["stall"]))}


def numbers(s):
    s = re.sub(r"K\d|DeepSeek-V3", "", s)
    return [float(v) for v in re.findall(r"\d+(?:\.\d+)?", s.replace(",", ""))]


def check(d):
    """Recompute from the file what the frame shows.  Returns the numbers a frame may hold."""
    raw = {r["stream"]: {k: float(v) for k, v in r.items() if k != "stream" and v != ""} for r in csv.DictReader(open(CSV))}
    allowed = {float(t) for t in TICKS}
    with open(os.path.join(os.path.dirname(CSV), "README.md"), encoding="utf-8") as f:  # the traced workload
        assert "4,096 tokens with balanced routing" in f.read() and "4,096 balanced tokens" in STREAMS[3][2]
    allowed.add(4096.0)
    for e in d["rows"]:
        r = raw[e["stream"]]
        assert abs(r["exec_pct"] + r["stall_pct"] + r["wait_pct"] + r["idle_pct"] - 100) < 0.03, (e["stream"], "the four states")
        assert abs(r["stall_inside_matrix_slots_pct"] + r["stall_with_matrix_unit_idle_pct"] - r["stall_pct"]) < 0.03, e["stream"]
        assert e["busy"] == r["matrix_unit_busy_pct_of_wavefront_lifetime"] and e["stall"] == r["stall_pct"], e["stream"]
        if "matrix_unit_busy_pct_of_wall_clock" in r:  # one wavefront per matrix unit: both shares are one number
            assert r["matrix_unit_busy_pct_of_wall_clock"] == e["busy"], e["stream"]
        allowed |= {float(pct(e["busy"])), float(pct(e["stall"]))}
    k1, k2, k3, z = [raw[s] for s, _, _ in STREAMS]
    assert k1["stall_pct"] == max(r["stall_pct"] for r in (k1, k2, k3, z)), "K1 is drawn with the most STALL"
    assert k1["matrix_unit_busy_pct_of_wavefront_lifetime"] > 99 and k1["stall_with_matrix_unit_idle_pct"] == 0
    assert z["stall_pct"] < min(k2["stall_pct"], k3["stall_pct"]), "the sweeps show no more STALL than their mix"
    want = f"Nothing but matrix instructions: {k1['matrix_unit_busy_pct_of_wavefront_lifetime']:.2f} % busy, drawn {k1['stall_pct']:.2f} % STALL."
    assert d["caption"] == want, (d["caption"], want)
    assert len(d["caption"]) <= style.CAPTION_MAX
    return allowed


# Layout, shown px.
M = style.MARGIN
X0, PX_PCT = 232, 4.1  # the bars start here; shown px per percent
BAR_H, PITCH, GROUP = 22, 25, 64  # a bar, bar to bar, kernel to kernel
Y0 = 60
H = Y0 + GROUP * len(STREAMS) - (GROUP - PITCH - BAR_H) + 8 + 18 + 32 + 44


class Recording(Canvas):
    """A canvas that remembers its strings, for the check."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.strings = []

    def text(self, x, y, s, *a, **k):
        self.strings.append(s)
        super().text(x, y, s, *a, **k)


def draw(d):
    c = Recording(H)
    c.text(M, 34, TITLE, "title", "semibold")
    ya = Y0 + GROUP * len(STREAMS) - (GROUP - PITCH - BAR_H) + 8
    c.vrule(X0 + PX_PCT * 100, Y0 - 4, ya - Y0 + 4, "hairline")
    for i, e in enumerate(d["rows"]):
        y = Y0 + GROUP * i
        c.text(M, y + BAR_H / 2 - 1, e["name"], "label", "medium", "ink", "lm")
        assert M + c.text_width(e["what"]) <= X0 - 8, (e["what"], "the row's second line runs into its bars")
        c.text(M, y + PITCH + BAR_H / 2 - 1, e["what"], "label", "regular", "ink 2", "lm")
        for k, (key, role, name) in enumerate(SERIES):
            yb = y + PITCH * k
            c.rect(X0, yb, PX_PCT * e[key], BAR_H, role)
            c.text(X0 + PX_PCT * e[key] + 6, yb + BAR_H / 2 - 1, pct(e[key]) + " %", "label", "regular", "ink", "lm")
            if i == 0:
                c.text(X0 + 8, yb + BAR_H / 2 - 1, name, "label", "medium", "ink", "lm")
    c.hrule(X0, ya, PX_PCT * 100 + 1)
    for t in TICKS:
        c.vrule(X0 + PX_PCT * t, ya, 5)
        c.text(X0 + PX_PCT * t, ya + 18, str(t), "label", "regular", "ink 2", "ms")
    c.text(M, ya + 18, AXIS, "label", "regular", "ink 2", "ls")
    c.text(M, H - 44, d["caption"], "caption", "medium")
    assert c.text_width(PROVENANCE, "provenance") <= style.WIDTH - 2 * M, "the provenance line is too long"
    c.text(M, H - 22, PROVENANCE, "provenance", "regular", "ink 2")
    return c


def publish(c, name, review=None, level=7):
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
    publish(c, "calibration", review)
