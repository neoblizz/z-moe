"""This module defines the look of every drawing in this repository, that is, one dictionary of roles, the
type, the sizes and the timing.

A drawing script names a role ("work", "ink 2") and never a hex value.  Sizes are in px at the shown width
(720).  The canvas is drawn at twice that width, so one shown px is two canvas px.
"""

import os

HERE = os.path.dirname(os.path.abspath(__file__))

SCALE = 2  # canvas px per shown px
WIDTH = 720  # shown px; the canvas is 1,440 px wide
MARGIN = 20  # surface around the drawing, shown px

# Roles.  Blue is work, orange is the baseline, aqua is partial outputs and their sum; nothing else has a hue.
ROLES = {
    "surface": "#f8f7f4",  # the paper panel, painted
    "edge": "#d8d5ce",  # the panel's edge, 1 px
    "ink": "#1b1b1b",  # titles, numbers, cut marks
    "ink 2": "#66635c",  # labels, axis text, provenance
    "rule": "#c4c1b8",  # axes, cell outlines, the dashed outline of idle
    "hairline": "#e5e2da",  # guides
    "work": "#257de0",
    "work 2": "#86b6ee",  # work, second step
    "baseline": "#f47230",  # never text
    "partial": "#00b894",  # partial outputs and their sum; never text
    "neutral": "#8c8c8c",
}

# Text is the only anti-aliased thing, so a frame holds the roles and the steps between a text color and
# what it stands on.  (text role, ground role, steps between the two): the ramps the GIF palette carries.
TEXT_ON = [("ink", "surface", 12), ("ink 2", "surface", 9), ("ink", "work", 8), ("ink", "work 2", 8)]

FONTS = {
    "regular": "FiraSans-Regular.otf",  # labels
    "medium": "FiraSans-Medium.otf",  # lane names, captions
    "semibold": "FiraSans-SemiBold.otf",  # the one title
    "mono": "FiraMono-Regular.otf",  # code, and numbers that change on screen
}
FONT_DIR = os.path.join(HERE, "fonts")

SIZES = {"title": 18, "caption": 15, "label": 14, "provenance": 12}  # shown px

# Lines, shown px.
RULE = 1
MARK = 2  # cut marks and end marks
DASH = (4, 4)  # idle: on, off

# Time, ms.  A GIF delay is a whole hundredth of a second and never below 20 ms.
MOVE_MS = 80
FIRST_HOLD_MS = 1500
LAST_HOLD_MS = 2500
EASE = (0.4, 0.0, 0.2, 1.0)  # cubic-bezier, for things moved to make a point; measured things move linearly
CAPTION_MAX = 70  # characters
