"""This script draws bubbles.gif, which shows the matrix units of 32 traced compute units over time, for the
baseline's two kernels and for Z-MoE.

    PYTHONPATH=. python3 docs/anim/bubbles.py [--review DIR]

Every number in a frame comes from data(), which reads the results/ directory.  check() recomputes the numbers
and stops on a difference.
"""

import csv
import os
import sys

import numpy as np
from PIL import Image

import style
from engine import Canvas, Timeline, px, quantize, rgb

RESULTS = os.path.join(style.HERE, "..", "..", "results")
KERNELS = ["baseline_first_kernel", "baseline_second_kernel", "zmoe"]
BINS_PER_FRAME = 4  # the playhead crosses four bins of 25/3 us in a moving frame
FPS = 1000 / style.MOVE_MS

TITLE = "Matrix-unit activity during one call"
NAMES = ["baseline (two kernels)", "Z-MoE (one kernel)"]
COUNTED = "matrix instructions per matrix unit"
SECOND = "second kernel"
SUM = "the sum of partial outputs"
ENDS = ["A lane ends at the", "span of its traced", "launches over all", "{units} compute units."]
PROVENANCE = ("4,096 balanced tokens, system B. One traced launch per kernel, {traced} of {units} compute units. "
              "A traced launch is not a timing.")
HELD = "Held timing on system B is {z} µs (Z-MoE) and {b} µs (baseline)."  # the traces are system B's
SAME = "Both lanes issue {n} matrix instructions on every matrix unit."


def read(name):
    with open(os.path.join(RESULTS, name), newline="") as f:
        return list(csv.DictReader(f))


def num(v):
    return f"{int(round(float(v))):,}"


def data():
    """The levels per unit and bin, the counters, the ends and the sentences the frames show."""
    z = np.load(os.path.join(RESULTS, "matrix_units.npz"))
    rows = {r["kernel"]: r for r in read("matrix_units_summary.csv")}
    bin_us = float(z["bin_us"])
    d = {"bin_us": bin_us, "levels": {}, "count": {}, "span": {}, "busy": {}}
    for k in KERNELS:
        busy = z[k + "_busy"].astype(np.float64)
        d["levels"][k] = np.floor(busy * 10 + 0.5).astype(int)  # tenths of the row height
        per_unit = int(rows[k]["matrix_instructions_per_matrix_unit"])
        in_bin = busy / busy.sum(axis=1, keepdims=True) * per_unit  # a bin's share of a unit's instructions
        d["count"][k] = np.concatenate([[0.0], np.cumsum(in_bin.mean(axis=0))])  # at the bin edges
        d["span"][k] = int(rows[k]["kernel_span_us_all_units"])
        d["busy"][k] = float(rows[k]["busy_pct_mean"])
    d["boundary"] = d["span"][KERNELS[0]]
    d["ends"] = [d["boundary"] + d["span"][KERNELS[1]], d["span"]["zmoe"]]
    d["sum_from"] = (int(np.nonzero(z["zmoe_busy"].max(axis=0))[0].max()) + 1) * bin_us  # no unit busy after it
    d["per_unit"] = int(rows["zmoe"]["matrix_instructions_per_matrix_unit"])
    cal = {r["stream"]: r for r in read("trace_calibration.csv")}
    work = float(cal["zmoe_work_phase"]["matrix_unit_busy_pct_of_wall_clock"])
    rec = [r for r in read("table_of_record.csv")
           if (r["point"], r["system"], r["variant"], r["mode"]) == ("showcase", "B", "default", "sync")]
    assert len(rec) == 1
    units = 8 * int(rows["zmoe"]["traced_compute_units"])  # one compute unit of 8 is traced
    d["second_per_us"] = FPS * BINS_PER_FRAME * bin_us
    b1, b2, bz = (num(d["busy"][k]) for k in KERNELS)
    d["text"] = {
        "busy": [f"matrix units busy {b1} % of the time in the first kernel and {b2} % in the second",
                 f"matrix units busy {bz} % of the call and {num(work)} % of the time before the sum"],
        "ends": [num(v) + " µs" for v in d["ends"]],
        "note": [s.format(units=units) for s in ENDS],
        "provenance": PROVENANCE.format(traced=rows["zmoe"]["traced_compute_units"], units=units),
        "held": HELD.format(z=num(rec[0]["mean_us"]), b=num(rec[0]["baseline_mean_us"])),
        "same": SAME.format(n=num(d["per_unit"])),
        "scale": f"1 s of animation = {num(d['second_per_us'])} µs",
    }
    d["raw"] = {"z": z, "rows": rows, "work": work, "rec": rec[0], "units": units}
    return d


def counters(d, t):
    """Matrix instructions per matrix unit issued up to t us of each lane, mean of the 32 units."""
    def upto(k, at):
        c = d["count"][k]
        edges = np.minimum(np.arange(len(c)) * d["bin_us"], d["span"][k])  # the last bin ends with the launch
        return float(np.interp(at, edges, c))

    base = upto(KERNELS[0], t) + upto(KERNELS[1], t - d["boundary"])
    return [int(round(base)), int(round(upto("zmoe", t)))]


def check(d):
    """Check every number of a frame against the files it comes from."""
    z, rows, rec = d["raw"]["z"], d["raw"]["rows"], d["raw"]["rec"]
    per = {k: int(rows[k]["matrix_instructions_per_matrix_unit"]) for k in KERNELS}
    for k in KERNELS:
        assert (z[k + "_matrix_instructions"] == 4 * per[k]).all(), k  # four matrix units per compute unit
        share = z[k + "_busy"].sum(axis=1) * d["bin_us"] / z[k + "_unit_span_us"] * 100
        assert abs(share.mean() - float(rows[k]["busy_pct_mean"])) < 0.01, (k, share.mean())
        assert z[k + "_busy"].shape == (32, int(rows[k]["bins"]))
        assert (z[k + "_unit_start_us"] + z[k + "_unit_span_us"]).max() <= d["span"][k] + 0.5, k
    assert per[KERNELS[0]] + per[KERNELS[1]] == per["zmoe"] == d["per_unit"] == 172032
    assert counters(d, 0.0) == [0, 0] and counters(d, d["ends"][0]) == [d["per_unit"]] * 2
    assert counters(d, d["boundary"])[0] == per[KERNELS[0]], counters(d, d["boundary"])
    assert counters(d, d["sum_from"])[1] == d["per_unit"]
    assert d["ends"] == [1846 + 953, 2191] and d["boundary"] == 1846, d["ends"]
    t = d["text"]
    assert t["ends"] == ["2,799 µs", "2,191 µs"], t["ends"]
    assert [round(d["busy"][k]) for k in KERNELS] == [56, 54, 75] and round(d["raw"]["work"]) == 83
    assert "56 %" in t["busy"][0] and "54 %" in t["busy"][0] and "75 %" in t["busy"][1] and "83 %" in t["busy"][1]
    assert (rec["system"], rec["tokens"], rec["routing"]) == ("B", "4096", "balanced") and "system B" in d["text"]["provenance"]
    assert abs(float(rec["mean_us"]) - 2200.3) < 0.05 and abs(float(rec["baseline_mean_us"]) - 2679.2) < 0.05
    assert t["held"] == "Held timing on system B is 2,200 µs (Z-MoE) and 2,679 µs (baseline)." and "172,032" in t["same"]
    assert d["raw"]["units"] == 256 and "32 of 256" in t["provenance"] and "256" in t["note"][3]
    assert abs(d["second_per_us"] - 12.5 * 4 * 25 / 3) < 1e-6 and t["scale"] == "1 s of animation = 417 µs"
    for s in (t["held"], t["same"]):
        assert len(s) <= style.CAPTION_MAX, (len(s), s)
    print("check: every number of bubbles agrees with results/")


# Layout, shown px.  A bin of 25/3 us is 2 px wide; a row is 5 px high in ten levels, on a pitch of 5.5.
H = 596
M = style.MARGIN
X0 = M
PX_US = 2 / (25 / 3)
ROW_H, PITCH, ROWS = 5, 5.5, 32
LANE_Y = [68, 300]
LANE_H = PITCH * (ROWS - 1) + ROW_H
AXIS_Y = 506
TICKS = [0, 500, 1000, 1500, 2000, 2500]
MOVING = 84


def tx(t):
    return X0 + PX_US * t


def strip(levels, role, start, end):
    """One kernel's rows as an image.  A row has a track and, in every bin, a bar whose height is its level in
    tenths of the row height.  start and end are in us on the lane's axis, and the picture is cut at end."""
    bw = px(2)
    n = px(tx(end)) - px(tx(start))
    a = np.zeros((px(LANE_H), n, 3), np.uint8)
    a[:] = rgb("surface")
    on = np.repeat(levels, bw, axis=1)[:, :n]
    for r in range(ROWS):
        y0 = px(PITCH * r)
        a[y0 : y0 + px(ROW_H)] = rgb("hairline")
        for j in range(px(ROW_H)):  # j px above the row's floor
            a[y0 + px(ROW_H) - 1 - j, : on.shape[1]][on[r] > j] = rgb(role)
    return Image.fromarray(a, "RGB")


def lanes(d):
    """The two finished lanes and the same lanes with nothing but their tracks."""
    k1, k2, kz = KERNELS
    full, empty = [], []
    for parts in ([(k1, "baseline", 0, d["boundary"]), (k2, "baseline", d["boundary"], d["ends"][0])],
                  [(kz, "work", 0, d["ends"][1])]):
        w = px(tx(parts[-1][3])) - px(X0)
        a, b = Image.new("RGB", (w, px(LANE_H)), rgb("surface")), Image.new("RGB", (w, px(LANE_H)), rgb("surface"))
        for k, role, t0, t1 in parts:
            a.paste(strip(d["levels"][k], role, t0, t1), (px(tx(t0)) - px(X0), 0))
            b.paste(strip(d["levels"][k] * 0, role, t0, t1), (px(tx(t0)) - px(X0), 0))
        full.append(a)
        empty.append(b)
    return full, empty


def frame(d, pictures, caption, head=None, busy=False):
    """Draw one frame.

    head: the playhead in us.  None draws the finished picture, without a playhead.
    busy: the busy shares are written beside the lane names."""
    c = Canvas(H)
    t = d["text"]
    at = d["ends"][0] if head is None else head
    full, empty = pictures
    c.text(M, 34, TITLE, "title", "semibold")
    c.text(c.w - M, 34, t["scale"], "label", "regular", "ink 2", "rs")
    count = counters(d, at)
    for i, y in enumerate(LANE_Y):
        c.text(M, y - 8, NAMES[i], "label", "medium")
        if busy:
            x = M + c.text_width(NAMES[i], "label", "medium") + 12
            assert x + c.text_width(t["busy"][i]) <= c.w - M, "the busy shares run past the frame"
            c.text(x, y - 8, t["busy"][i], "label", "regular")
        c.im.paste(empty[i], (px(X0), px(y)))
        w = min(px(tx(at)) - px(X0), full[i].width)
        c.im.paste(full[i].crop((0, 0, w, full[i].height)), (px(X0), px(y)))
        yf = y + LANE_H + 18
        c.text(M + 60, yf, f"{count[i]:,}", "label", "mono", "ink", "rs")
        c.text(M + 68, yf, COUNTED, "label", "regular", "ink 2")
        if at >= d["ends"][i]:
            x = tx(d["ends"][i])
            c.vrule(x, y - 4, LANE_H + 8, "ink", style.MARK)
            if i == 0:
                c.text(x - 6, yf, t["ends"][i], "label", "medium", "ink", "rs")
            else:
                c.text(x + 8, yf, t["ends"][i], "label", "medium", "ink", "ls")
    y = LANE_Y[0]
    c.vrule(tx(d["boundary"]), y - 4, LANE_H + 22, "ink 2")
    c.text(tx(d["boundary"]) + 6, y + LANE_H + 18, SECOND, "label", "regular", "ink 2")
    y = LANE_Y[1]
    if at > d["sum_from"]:
        x0, x1 = tx(d["sum_from"]), tx(min(at, d["ends"][1]))
        c.rect(x0, y + LANE_H + 2, x1 - x0, 3, "partial")
        c.text(tx(d["ends"][1]) - 6, y + LANE_H + 18, SUM, "label", "regular", "ink 2", "rs")
    for k, s in enumerate(t["note"]):
        c.text(tx(d["ends"][1]) + 22, y + 22 + 18 * k, s, "label", "regular", "ink 2")
    c.hrule(X0, AXIS_Y, px(tx(d["ends"][0])) / 2 - X0 + style.MARK)
    for v in TICKS:
        c.vrule(tx(v), AXIS_Y, 5)
        c.text(tx(v), AXIS_Y + 18, f"{v:,}", "label", "regular", "ink 2", "ms")
    c.text(tx(TICKS[-1]) + c.text_width(f"{TICKS[-1]:,}") / 2 + 4, AXIS_Y + 18, "µs", "label", "regular", "ink 2")
    if head is not None:
        for i, y in enumerate(LANE_Y):
            if head < d["ends"][i]:  # past a lane's end its end mark stands, and the playhead has nothing to cross
                c.vrule(tx(head), y - 4, LANE_H + 8, "ink", style.MARK)
    assert len(caption) <= style.CAPTION_MAX, (len(caption), caption)
    c.text(M, H - 44, caption, "caption", "medium")
    assert c.text_width(t["provenance"], "provenance") <= style.WIDTH - 2 * M, "the provenance line is too long"
    c.text(M, H - 22, t["provenance"], "provenance", "regular", "ink 2")
    return c


class SmallTimeline(Timeline):
    """A Timeline whose GIF stores, from the second frame on, only the changed pixels.  The others are
    written as one transparent index, which the frame before shows through.  The pictures are the same."""

    def save_gif(self, path):
        ims = [quantize(im) for im, _, _ in self.frames]
        clear = 255  # past the palette of style.py, so no drawn pixel has it
        assert all(np.asarray(im).max() < clear for im in ims)
        out = [ims[0]]
        for before, after in zip(ims, ims[1:]):
            a = np.array(after)
            a[a == np.asarray(before)] = clear
            im = Image.fromarray(a, "P")
            im.putpalette(after.getpalette())
            out.append(im)
        out[0].save(path, save_all=True, append_images=out[1:], duration=[ms for _, ms, _ in self.frames], loop=0,
                    optimize=False, disposal=1, transparency=clear)
        with Image.open(path) as gif:  # read it back: every frame must be the frame that was drawn
            assert gif.n_frames == len(ims)
            for i, im in enumerate(ims):
                gif.seek(i)
                assert (np.asarray(gif.convert("RGB")) == np.asarray(im.convert("RGB"))).all(), i


def timeline(d):
    tl = SmallTimeline()
    t, pictures = d["text"], lanes(d)
    tl.add(frame(d, pictures, t["held"], busy=True), style.FIRST_HOLD_MS, "finished")
    tl.add(frame(d, pictures, t["same"], head=0.0), 1000, "empty")
    for f in range(1, MOVING + 1):  # measured time: the playhead moves linearly
        tl.add(frame(d, pictures, t["same"], head=f * BINS_PER_FRAME * d["bin_us"]), style.MOVE_MS, "trace")
    tl.add(frame(d, pictures, t["held"], busy=True), style.LAST_HOLD_MS, "shares")
    return tl


if __name__ == "__main__":
    review = sys.argv[sys.argv.index("--review") + 1] if "--review" in sys.argv else None
    d = data()
    check(d)
    timeline(d).publish("bubbles", review)
