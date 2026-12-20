"""This script recomputes every number that a frame of schedule.gif or cut.gif shows and fails on a
difference.

    PYTHONPATH=. python3 docs/anim/check_numbers.py

The drawings take their numbers from zmoe.plan.  This script goes to the planner's own functions in
zmoe.kernel.cut instead, builds from them the sentences and labels a frame may carry, draws every frame
with a recording canvas and compares.  A number in a frame that the planner does not give is an error.
"""

import re
import sys

import cut as cut_anim
import engine
import schedule
from zmoe.kernel import cut as zc

WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 6: "six", 8: "eight"}
drawn = []
_text = engine.Canvas.text


def recording_text(self, x, y, s, *a, **k):
    drawn.append(s)
    return _text(self, x, y, s, *a, **k)


def numbers(s):
    return [float(v) for v in re.findall(r"\d+(?:\.\d+)?", s)]


def same(what, got, want):
    if got != want:
        sys.exit(f"FAIL {what}: the frame has {got!r}, the planner gives {want!r}")
    print(f"ok   {what}: {want}")


def check_schedule():
    g, U, nm = schedule.G, 32, 4  # four workgroups; a tile is 32 units and, in the 64-row build, 4 row blocks
    blocks = [-(-rows // 16) for rows in schedule.ROWS]
    m = zc.model(7168, 0, nm)
    ge, cut, tw = zc.cut_table(blocks, U, g, m)
    zc.check_table(blocks, U, ge, cut, tw)
    cost = [zc.cost_blocks(n, U, m) for n in blocks]
    start = [sum(cost[:t]) for t in range(len(cost))]
    total = sum(cost)

    def at(unit):  # a unit of the work line -> its place on the cost line; a cut tile counts by its units
        return start[unit // U] + cost[unit // U] * (unit % U) / U if unit < len(cost) * U else total

    turn = [sum(cost[w::g]) for w in range(g)]
    share = [at(cut[w + 1]) - at(cut[w]) for w in range(ge)]
    ideal = [w * total / ge for w in range(1, ge)]
    cuts = [at(cut[w]) for w in range(1, ge)]
    snapped = [w for w in range(1, ge) if cut[w] % U == 0]
    two = [t for t in range(len(cost)) if tw[t][1] > 1]
    d = schedule.data()
    same("row blocks of the six tiles", d["blocks"], blocks)
    same("cost blocks of the tiles", d["cost"], cost)
    same("tile starts on the cost line", d["start"], start)
    same("whole tiles in turn, lane ends", d["turn_ends"], turn)
    same("the cut in units", d["cut_units"], list(cut))
    same("ideal cuts", d["ideal"], ideal)
    same("cuts on the cost line", d["cuts"], cuts)
    same("shares", d["share_ends"], share)
    same("tiles with two writers", d["two_writers"], two)
    same("one cut snaps, by one block", [(w, cuts[w - 1] - ideal[w - 1]) for w in snapped], [(2, 1.0)])
    same("a tile with more row blocks costs more", [c for _, c in sorted(set(zip(blocks, cost)))], sorted(set(cost)))
    same("writers of the cut tiles", [tw[t][1] for t in two], [2] * len(two))
    b = [str(v) for v in blocks]
    want = [
        "A lane ends at the total cost of its workgroup. Dashed cells are idle.",
        "A tile with more row blocks costs more and is drawn longer.",
        "Each workgroup takes the next whole tile.",
        f"{WORDS[ge - 1].capitalize()} cuts make {WORDS[ge]} equal shares. "
        f"{WORDS[len(snapped)].capitalize()} cut snaps to a tile boundary.",
        f"Each workgroup takes one share. Tiles {two[0]} and {two[1]} have {WORDS[tw[two[0]][1]]} writers each.",
    ]
    same("captions of schedule", schedule.CAPTIONS, want)
    same("title of schedule", schedule.TITLE, f"Two schedules of {WORDS[len(b)]} tiles on {WORDS[ge]} workgroups")
    same("name of the line", schedule.LINE_NAME, f"the {WORDS[len(b)]} tiles of the call on one line, in cost blocks")
    same("provenance of schedule", schedule.PROVENANCE,
         f"{WORDS[len(b)].capitalize()} tiles with {', '.join(b[:-1])} and {b[-1]} row blocks on {WORDS[ge]} workgroups. "
         "Costs are computed by the planner and are not measured.")
    same("names", schedule.NAMES, ["whole tiles handed out in turn", f"one line cut into {WORDS[ge]} equal shares"])
    ticks = [v for v in schedule.AXIS_TICKS if v <= max(turn)] + [v for v in schedule.LINE_TICKS if v <= total]
    allowed = set(range(len(cost))) | set(blocks) | set(turn) | set(share) | set(ideal) | set(cuts) | set(ticks) | {total}
    return allowed, schedule.timeline(d)


def check_cut():
    g, U, tiles = cut_anim.G, 32, len(cut_anim.IDS[0])  # one token: every expert of it is one tile of one row block
    T = tiles * U
    m = zc.model(7168, 0, 1)
    ge, cut, tw = zc.cut_table([1] * tiles, U, g, m)
    zc.check_table([1] * tiles, U, ge, cut, tw)
    d = cut_anim.data()
    same("units on the line", (d["tiles"], d["U"], d["T"]), (tiles, U, T))
    same("the cut", d["cut"], [w * T // g for w in range(g + 1)])
    same("the cut, by the planner's table", d["cut"], list(cut))
    same("w * T / g before the floor", d["ideal"], [w * T / g for w in range(g + 1)])
    same("formula", d["formula"], f"cut[w] = w * {T} // {g}")
    same("divmod", d["divmod_text"], f"divmod({d['unit']}, {U}) = {divmod(d['unit'], U)}")
    same("gloss", d["gloss"], f"unit {d['unit']} is slice {d['unit'] % U} of tile {d['unit'] // U}")
    same("owner of the traced unit", d["owner"][d["unit"]], max(w for w in range(g) if cut[w] <= d["unit"]))
    want = [
        "The number under a mark is cut[w], the first unit of workgroup w.",
        f"Each of the {WORDS[tiles]} experts of the token is one tile of {U} units.",
        f"The tiles are laid end to end, so that unit = {U} x tile + slice.",
        "Workgroup w owns the units from cut[w] to cut[w + 1].",
        "A divmod gives the tile of a unit without a table or a search.",
    ]
    same("captions of cut", cut_anim.CAPTIONS, want)
    same("title of cut", cut_anim.TITLE, f"A work line of {T} units cut for {WORDS[g]} workgroups")
    same("provenance of cut", cut_anim.PROVENANCE,
         f"One token and its {WORDS[tiles]} experts on {WORDS[g]} workgroups, with the kernel's equal-unit cut.")
    allowed = set(range(tiles + 1)) | set(cut) | {round(w * T / g, 1) for w in range(g + 1)} | {T, g, U, d["unit"]}
    allowed |= set(divmod(d["unit"], U))
    return allowed, cut_anim.timeline(d)


if __name__ == "__main__":
    engine.Canvas.text = recording_text
    for name, check in (("schedule", check_schedule), ("cut", check_cut)):
        drawn.clear()
        allowed, tl = check()
        seen = {v for s in drawn for v in numbers(s)}
        same(f"numbers in the {len(tl.frames)} frames of {name} that the planner does not give", sorted(seen - allowed), [])
        print(f"ok   {name}: {len(set(drawn))} different strings, {len(seen)} different numbers")
    print("PASS")
