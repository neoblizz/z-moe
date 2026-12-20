"""This module is a small drawing engine.  It draws rectangles, rules and text on the pixel grid, collects
frames with their durations and writes GIF and PNG files.

Coordinates are in px at the shown width.  Every edge is rounded to the canvas grid, so text is the only
anti-aliased thing and a frame holds nothing but the palette of style.py.

    python3 docs/anim/engine.py /tmp/test.png      # draws one test frame
    python3 docs/anim/engine.py --palette          # prints the palette of every GIF
"""

import os
import sys

from PIL import Image, ImageDraw, ImageFont

import style

S = style.SCALE
_fonts = {}


def rgb(role):
    h = style.ROLES[role]
    return tuple(int(h[i : i + 2], 16) for i in (1, 3, 5))


def px(v):
    """Shown px to canvas px, on the grid."""
    return int(round(v * S))


def font(face, size):
    key = (face, size)
    if key not in _fonts:
        path = os.path.join(style.FONT_DIR, style.FONTS[face])
        _fonts[key] = ImageFont.truetype(path, px(style.SIZES.get(size, size)), layout_engine=ImageFont.Layout.RAQM)
    return _fonts[key]


def ease(t):
    """The one easing curve, cubic-bezier(0.4, 0, 0.2, 1).
    It maps progress 0..1 to position 0..1."""
    x1, y1, x2, y2 = style.EASE
    if t <= 0.0 or t >= 1.0:
        return min(1.0, max(0.0, t))

    def bez(a, b, u):
        return 3 * a * u * (1 - u) ** 2 + 3 * b * u * u * (1 - u) + u**3

    lo, hi = 0.0, 1.0
    for _ in range(40):  # x(u) is monotone: bisect for u
        u = (lo + hi) / 2
        lo, hi = (u, hi) if bez(x1, x2, u) < t else (lo, u)
    return bez(y1, y2, (lo + hi) / 2)


def lerp(a, b, t):
    return a + (b - a) * t


class Canvas:
    """One frame, with its width and height in shown px.
    The panel edge is drawn at once."""

    def __init__(self, height, width=style.WIDTH):
        self.w, self.h = width, height
        self.im = Image.new("RGB", (px(width), px(height)), rgb("surface"))
        self.d = ImageDraw.Draw(self.im)
        self.d.fontmode = "L"
        e = px(style.RULE)
        self.d.rectangle([0, 0, px(width) - 1, px(height) - 1], fill=rgb("edge"))
        self.d.rectangle([e, e, px(width) - 1 - e, px(height) - 1 - e], fill=rgb("surface"))

    def rect(self, x, y, w, h, role):
        """Fill a rectangle whose top left corner is x, y."""
        x0, y0, x1, y1 = px(x), px(y), px(x + w), px(y + h)
        if x1 > x0 and y1 > y0:
            self.d.rectangle([x0, y0, x1 - 1, y1 - 1], fill=rgb(role))

    def hrule(self, x, y, length, role="rule", weight=style.RULE):
        self.rect(x, y, length, weight, role)

    def vrule(self, x, y, length, role="rule", weight=style.RULE):
        self.rect(x, y, weight, length, role)

    def outline(self, x, y, w, h, role="ink", weight=style.RULE):
        """A solid outline, drawn inside the rectangle."""
        self.hrule(x, y, w, role, weight)
        self.hrule(x, y + h - weight, w, role, weight)
        self.vrule(x, y, h, role, weight)
        self.vrule(x + w - weight, y, h, role, weight)

    def dashed(self, x, y, w, h, role="rule", weight=style.RULE):
        """A dashed outline inside the rectangle.  This empty cell is how idle is drawn."""
        on, off = style.DASH
        for a in range(0, int(w), on + off):
            n = min(on, w - a)
            self.hrule(x + a, y, n, role, weight)
            self.hrule(x + a, y + h - weight, n, role, weight)
        for a in range(0, int(h), on + off):
            n = min(on, h - a)
            self.vrule(x, y + a, n, role, weight)
            self.vrule(x + w - weight, y + a, n, role, weight)

    def text(self, x, y, s, size="label", face="regular", role="ink", anchor="ls"):
        """Draw text with tabular figures.

        anchor: l, m or r, then s (baseline), m (middle) or a (top)."""
        self.d.text((px(x), px(y)), s, font=font(face, size), fill=rgb(role), anchor=anchor, features=["tnum"])

    def text_width(self, s, size="label", face="regular"):
        return self.d.textlength(s, font=font(face, size), features=["tnum"]) / S


def palette(names=False):
    """The fixed palette of a file.
    It holds the roles and then the steps between a text color and its ground."""
    cols = {rgb(r): r for r in style.ROLES}
    for fg, bg, n in style.TEXT_ON:
        a, b = rgb(fg), rgb(bg)
        for i in range(1, n + 1):
            c = tuple(int(round(lerp(a[k], b[k], i / (n + 1)))) for k in range(3))
            cols.setdefault(c, f"{fg} to {bg}, step {i} of {n}")
    return cols if names else list(cols)


def quantize(im):
    cols = palette()
    pal = Image.new("P", (1, 1))
    flat = [v for c in cols for v in c]
    pal.putpalette(flat + list(cols[0]) * (256 - len(cols)))
    return im.quantize(palette=pal, dither=Image.Dither.NONE)


class Timeline:
    """Frames with their durations in ms."""

    def __init__(self):
        self.frames = []  # (RGB image, ms, scene name)

    def add(self, canvas, ms=style.MOVE_MS, scene=""):
        assert ms >= 20 and ms % 10 == 0, "a GIF delay is a whole hundredth of a second, 20 ms or more"
        if self.frames and self.frames[-1][0].tobytes() == canvas.im.tobytes():  # nothing moved: one longer frame
            im, before, scene = self.frames.pop()
            ms += before
        self.frames.append((canvas.im, ms, scene))

    def seconds(self):
        return sum(ms for _, ms, _ in self.frames) / 1000.0

    def save_gif(self, path):
        ims = [quantize(im) for im, _, _ in self.frames]
        ims[0].save(
            path,
            save_all=True,
            append_images=ims[1:],
            duration=[ms for _, ms, _ in self.frames],
            loop=0,
            optimize=False,
            disposal=1,
        )

    def save_png(self, path, index=0):
        quantize(self.frames[index][0]).convert("RGB").save(path, optimize=True)

    def scene_frames(self):
        """Frame 0, the middle frame of every scene and the last frame."""
        by = {}
        for i, (_, _, scene) in enumerate(self.frames):
            by.setdefault(scene, []).append(i)
        mids = [v[len(v) // 2] for v in by.values()]
        return sorted(set([0] + mids + [len(self.frames) - 1]))

    def save_sheet(self, path, every=4, width=480, cols=3):
        """A contact sheet for review.
        It shows every fourth frame, numbered, in a grid."""
        pick = sorted(set(list(range(0, len(self.frames), every)) + [len(self.frames) - 1]))
        w0, h0 = self.frames[0][0].size
        h = width * h0 // w0
        rows = -(-len(pick) // cols)
        sheet = Image.new("RGB", (cols * (width + 8) + 8, rows * (h + 30) + 8), (255, 255, 255))
        d = ImageDraw.Draw(sheet)
        f = font("mono", 8)
        for k, i in enumerate(pick):
            im, ms, scene = self.frames[i]
            x, y = 8 + (k % cols) * (width + 8), 8 + (k // cols) * (h + 30)
            sheet.paste(im.resize((width, h), Image.LANCZOS), (x, y + 22))
            d.text((x, y + 2), f"frame {i}  {ms} ms  {scene}", font=f, fill=(0, 0, 0))
        sheet.save(path)


def _publish(self, name, review=None):
    """Write ../fig/<name>.gif and <name>.png (frame 0).  With a review directory, also write a sheet
    and key frames."""
    fig = os.path.join(style.HERE, "..", "fig")
    os.makedirs(fig, exist_ok=True)
    gif = os.path.normpath(os.path.join(fig, name + ".gif"))
    self.save_gif(gif)
    self.save_png(gif[:-4] + ".png", 0)
    ms = [m for _, m, _ in self.frames]
    print(f"{gif}: {os.path.getsize(gif)} bytes, {len(ms)} frames, {sum(ms) / 1000:.2f} s, delays {ms}")
    if review:
        self.save_sheet(os.path.join(review, f"{name}_sheet.png"))
        for i in self.scene_frames():
            self.frames[i][0].save(os.path.join(review, f"{name}_f{i:03d}.png"))


Timeline.publish = _publish


def _self_test(path):
    c = Canvas(200)
    m = style.MARGIN
    c.text(m, m + 14, "Engine test: 0123456789", "title", "semibold")
    for i, role in enumerate(["work", "work 2", "baseline", "partial", "neutral"]):
        c.rect(m + i * 100, 50, 99, 22, role)
        c.text(m + i * 100 + 49.5, 61, str(i), "label", "medium", "ink", "mm")
    c.dashed(m, 80, 199, 22)
    c.outline(m + 210, 80, 60, 22)
    c.hrule(m, 112, 400)
    for i in range(5):
        c.vrule(m + i * 100, 112, 5)
        c.text(m + i * 100, 130, str(i * 25), "label", "regular", "ink 2", "ms")
    c.vrule(m + 150, 44, 64, "ink", style.MARK)
    c.text(m, 160, "cut[w] = w * 256 // 6", "label", "mono")
    c.text(m, 184, "A caption line in Fira Sans Medium, 15 px shown.", "caption", "medium")
    c.text(700, 184, "provenance, 12 px", "provenance", "regular", "ink 2", "rs")
    quantize(c.im).convert("RGB").save(path)
    print(path, "palette entries:", len(palette()), "ease(0.5) =", round(ease(0.5), 3))


if __name__ == "__main__":
    if "--palette" in sys.argv:
        for c, name in palette(names=True).items():
            print("#%02x%02x%02x  %s" % (*c, name))
    else:
        _self_test(sys.argv[1] if len(sys.argv) > 1 else "/tmp/engine_test.png")
