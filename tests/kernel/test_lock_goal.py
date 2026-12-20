"""Tests of lock_on against the rows of the goal matrix with replayed prefill routing.

The build with every default plus lock_on=True goes through those rows by the matrix's own code and by the
matrix's own rule.  The code is goal_matrix.run, which uses the same inputs and the grids g in
{1, 2, 7, 64, 255, 256, 257} and makes each call into a NaN-filled y.

    python -m pytest tests/kernel/test_lock_goal.py
"""

import pytest

import goal_matrix as GM

pytestmark = pytest.mark.gpu

LAUNCHES = 3
ROWS = [("gm_small", "mxfp4", 3), ("gm_small", "bf16", 3), ("dsv3", "mxfp4", 3), ("dsv3_tp8", "mxfp4", 3), ("gm_small", "mxfp4", 7), ("dsv3", "mxfp4", 7)]
SEEN = {}


@pytest.mark.parametrize("shape,wfmt,wseed", ROWS)
def test_lock_goal_real_prefill(shape, wfmt, wseed):
    rows = []
    GM.run(shape, wfmt, LAUNCHES, rows, wseed=wseed, only="prefill", lock_on=True)
    assert len(rows) == len(GM.GS) and [r["g"] for r in rows] == GM.GS and all("prefill" in r["routing"] and r["M"] > 256 for r in rows), [(r["routing"], r["g"]) for r in rows]
    assert all("locked" in r for r in rows), "not a lock build"
    bad = [(r["routing"], r["M"], r["g"], r["err_over_tol"], r["outside"], r["ties"], r["rep"], r["st"]) for r in rows if r["status"] not in ("PASS", "PASS(ties)")]
    assert not bad, bad
    SEEN[shape, wfmt, wseed] = [r["locked"] for r in rows]


def test_lock_goal_locked():
    """(runs behind the rows) the rule locked in some call of the DeepSeek-V3 rows."""
    got = {k: v for k, v in SEEN.items() if k[0] == "dsv3"}
    if not got:
        pytest.skip("the DeepSeek-V3 rows did not run in this session")
    assert any(kh > 0 for v in got.values() for kh in v), got
