"""Workload points by name, as the tables of this repository name them.

    showcase     4,096 tokens, balanced routing: every expert gets the same number of rows
    m<M>bal      M tokens, balanced routing
    m<M>uni      M tokens, uniform routing
    m<M>real     M tokens, replayed prefill routing
    m<M>dec      M tokens, replayed decode routing

Every point is the DeepSeek-V3 layer (E 256, K 8, H 7168, I 2048) with MXFP4 weights. Replayed routing reads the
routing trace: pass its path with --trace or set the environment variable ZMOE_ROUTING_TRACE
(`zmoe.workloads.load_trace`).
"""

from __future__ import annotations

import re

ROUTING = {"bal": "balanced", "uni": "uniform", "real": "replay:prefill", "dec": "replay:decode"}


def point(name: str) -> tuple[int, str]:
    """A point name -> (tokens, routing kind of `zmoe.workloads.make_routing`)."""
    if name == "showcase":
        return 4096, "balanced"
    m = re.fullmatch(r"m(\d+)(bal|uni|real|dec)", name)
    if not m:
        raise ValueError(f"{name!r} is not a point: showcase or m<M>bal, m<M>uni, m<M>real, m<M>dec")
    return int(m.group(1)), ROUTING[m.group(2)]


def points(names: str) -> list[str]:
    """A comma-separated list of point names, checked."""
    out = [n for n in names.split(",") if n]
    for n in out:
        point(n)
    return out
