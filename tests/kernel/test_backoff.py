"""Tests of ZMoeConfig.backoff, a random wait before a relaunch.  It is host code only and is on by default.

After a flag-wait deadline ZMoe.finish() sleeps a random time below backoff_ms before the first relaunch of a
call, and below twice that before the second.  The tests check the default and its validation, the bounds and the
counters, that the draws are private to the process, and that y is the same with the flag on and off.

    python -m pytest tests/kernel/test_backoff.py
"""

import dataclasses
import inspect
import os
import random
import re
import subprocess
import sys
import types

import pytest
import torch

from support import inputs
from zmoe.kernel import zmoe as Z
from zmoe.kernel.zmoe import ZMoe, ZMoeConfig

pytestmark = pytest.mark.gpu

DEV = "cuda"
inputs.SHAPES.setdefault("m2_small", (8, 2, 256, 512))  # E, K, H, I  (tests/kernel/test_early_regressions.py)
KW = dict(H=256, I=512, E=8, K=2, BM=16)


# ------------------------------------------------------------------------------------------- 1. default, validation
@pytest.mark.pins_default("backoff")
def test_backoff_default_and_validation():
    f = {x.name: x.default for x in dataclasses.fields(ZMoeConfig)}
    assert f["backoff"] is True and f["backoff_ms"] == 40.0  # on by default
    c = ZMoeConfig(**KW)
    assert c.backoff is True and c.backoff_ms == 40.0
    assert "backoff" not in Z.TAG_VALUES and "backoff_ms" not in Z.TAG_VALUES  # host code: no kernel depends on it
    assert ZMoeConfig(**KW, backoff_ms=0.0).backoff_ms == 0.0 and ZMoeConfig(**KW, backoff=False).backoff is False
    for bad in (-1, -1e-9, float("-inf"), float("nan")):
        with pytest.raises(ValueError, match="backoff_ms"):
            ZMoeConfig(**KW, backoff_ms=bad)
        with pytest.raises(ValueError, match="backoff_ms"):  # also with the flag off, and through replace()
            dataclasses.replace(ZMoeConfig(**KW, backoff=False), backoff_ms=bad)


# ------------------------------------------------------------------------------------------- 2. _backoff, host side
def _stub(**kw):
    return types.SimpleNamespace(cfg=types.SimpleNamespace(**kw), backoffs=0, backoff_s=0.0)


def test_backoff_bounds_and_counters(monkeypatch):
    slept = []
    monkeypatch.setattr(Z.time, "sleep", slept.append)
    N = 4000
    for attempt, bound in ((0, 0.040), (1, 0.080)):
        del slept[:]
        s = _stub(backoff=True, backoff_ms=40.0)
        for _ in range(N):
            ZMoe._backoff(s, attempt)
        assert len(slept) == N and s.backoffs == N and abs(s.backoff_s - sum(slept)) < 1e-9
        assert 0.0 <= min(slept) and max(slept) < bound, (attempt, min(slept), max(slept))
        assert max(slept) > 0.95 * bound and min(slept) < 0.05 * bound and len(set(slept)) == N  # the whole range, no repeats
        assert 0.45 * bound < sum(slept) / N < 0.55 * bound  # uniform: mean = half the bound (sigma of the mean 0.5 %)
    del slept[:]
    s = _stub(backoff=True, backoff_ms=5.0)  # the bound follows the field
    for attempt in (0, 1) * 500:
        ZMoe._backoff(s, attempt)
    assert max(slept[0::2]) < 0.005 and max(slept[1::2]) < 0.010 and max(slept[1::2]) > 0.005
    del slept[:]
    s = _stub(backoff=True, backoff_ms=0.0)  # bound 0: a wait of 0 s
    ZMoe._backoff(s, 1)
    assert slept == [0.0] and s.backoffs == 1 and s.backoff_s == 0.0
    del slept[:]
    s = _stub(backoff=False, backoff_ms=40.0)  # flag off: nothing
    for attempt in (0, 1):
        assert ZMoe._backoff(s, attempt) is None
    assert slept == [] and s.backoffs == 0 and s.backoff_s == 0.0


# ------------------------------------------------------------------------------------------- 3. private to the process
CHILD = "import random; random.seed(0); from zmoe.kernel.zmoe import _backoff_draw as d; print(repr([d(0.04) for _ in range(4)]))"


def test_backoff_draws_are_private_to_the_process():
    random.seed(1234)
    state = random.getstate()
    a = [Z._backoff_draw(0.04) for _ in range(8)]
    assert random.getstate() == state  # the global generator is not moved ..
    random.seed(1234)
    b = [Z._backoff_draw(0.04) for _ in range(8)]
    assert random.getstate() == state and not set(a) & set(b)  # .. and not read: seeded alike, other draws
    assert all(0.0 <= t < 0.04 for t in a + b)
    # forked children (the parent drew before): none repeats another's draws or the parent's next ones
    got = []
    for _ in range(4):
        r, w = os.pipe()
        pid = os.fork()
        if pid == 0:
            try:
                os.write(w, repr([Z._backoff_draw(0.04) for _ in range(4)]).encode())
            finally:
                os._exit(0)
        os.close(w)
        got.append(eval(os.read(r, 4096).decode()))
        os.close(r)
        assert os.waitpid(pid, 0)[1] == 0
    got.append([Z._backoff_draw(0.04) for _ in range(4)])
    flat = [t for g in got for t in g]
    assert len(flat) == 20 and len(set(flat)) == 20 and all(0.0 <= t < 0.04 for t in flat), got
    # processes started together, the global generator seeded alike in each
    ps = [subprocess.Popen([sys.executable, "-c", CHILD], stdout=subprocess.PIPE, text=True) for _ in range(3)]
    outs = [p.communicate(timeout=600)[0] for p in ps]
    assert all(p.returncode == 0 for p in ps), outs
    draws = [eval(o.strip().splitlines()[-1]) for o in outs]
    flat = [t for g in draws for t in g]
    assert len(flat) == 12 and len(set(flat)) == 12 and all(0.0 <= t < 0.04 for t in flat), draws


# ------------------------------------------------------------------------------------------- 4. where finish() waits
def test_backoff_is_reached_from_the_two_deadline_branches_only():
    src = "".join(inspect.getsource(mod) for mod in (Z, *Z.PARTS))
    calls = [m.start() for m in re.finditer(r"(?<!def )\b_backoff\(", src)]
    fin = inspect.getsource(ZMoe.finish)
    assert len(calls) == 2 and fin.count("self._backoff(attempt)") == 2  # both in finish(), with the call's relaunch count
    p1, rest = fin.split("if st & 16:")[0], fin.split("if st & 16:")[1]
    assert "if st & P1_FAIL:" in p1 and p1.count("self._backoff(attempt)") == 1  # the one-launch plan that gave up waiting
    assert p1.index("if n != 1 or attempt == 2:") < p1.index("self._backoff(attempt)")  # no wait before a raise
    assert re.search(r"else:\n\s+self\.retries \+= 1\n\s+self\._backoff\(attempt\)\n", rest)  # the flag-wait deadline (status 1)
    assert rest.index("if self._pending != 1 or attempt == 2:\n                break") < rest.index("self._backoff(attempt)")
    assert "while attempt < 3:" in fin  # attempt is 0 or 1 at a wait: at most two waits per call, bounds 40 and 80 ms
    assert "time.sleep" not in fin and src.count("time.sleep(") == 1  # the only sleep of the module is _backoff's


# ------------------------------------------------------------------------------------------- 5. on the GPU: on and off
def _bits(y):
    return y.view(torch.int16)


def test_backoff_on_and_off_same_y(monkeypatch):
    slept = []
    sleep = Z.time.sleep
    monkeypatch.setattr(Z.time, "sleep", lambda t: (slept.append(t), sleep(t))[1])
    W = inputs.make_weights("m2_small", "bf16", seed=1)
    inp = inputs.make_inputs(40, "uniform", weights=W, seed=1)
    ref = inp.reference()
    ys = {}
    for on in (True, False):
        del slept[:]
        op = ZMoe(ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=16, backoff=on), W.Wg, W.Wu, W.W2)
        y0 = op(inp.x, inp.topk_ids, inp.topk_w, g=64)  # no deadline: no wait, whatever the flag
        m = inputs.compare(y0, ref)
        assert not m["nan"] and m["n_bad"] == 0 and m["cos"] > 0.9999, (on, m)
        assert slept == [] and op.backoffs == 0 and op.backoff_s == 0.0 and op.retries == 0, (on, slept)
        y = op(inp.x, inp.topk_ids, inp.topk_w, g=64, y=torch.full((inp.M, W.H), float("nan"), dtype=torch.bfloat16, device=DEV), check=False)
        torch.cuda.synchronize()
        y.fill_(float("nan"))  # what a deadline leaves behind: unwritten y and the status word (tests/kernel/test_early_regressions.py)
        op.flags[0] = 1
        op.finish()
        assert op.retries == 1 and op.status() == 0 and torch.equal(_bits(y), _bits(y0)), on
        m = inputs.compare(y, ref)
        assert not m["nan"] and m["n_bad"] == 0 and m["cos"] > 0.9999, (on, m)
        if on:
            assert len(slept) == 1 and 0.0 <= slept[0] < 0.040 and op.backoffs == 1 and op.backoff_s == slept[0], slept
        else:
            assert slept == [] and op.backoffs == 0 and op.backoff_s == 0.0
        ys[on] = y
        # deadline 0: every reducer that has to wait gives up at once, also in the relaunches -> two waits, then the raise
        del slept[:]
        dead = ZMoe(ZMoeConfig(H=W.H, I=W.I, E=W.E, K=W.K, BM=16, deadline_s=0.0, backoff=on), W.Wg, W.Wu, W.W2)
        with pytest.raises(RuntimeError, match="deadline"):
            dead(inp.x, inp.topk_ids, inp.topk_w, g=64)
        assert dead.retries == 2 and dead.backoffs == (2 if on else 0) and len(slept) == dead.backoffs, (on, slept)
        if on:
            assert 0.0 <= slept[0] < 0.040 and 0.0 <= slept[1] < 0.080 and abs(dead.backoff_s - sum(slept)) < 1e-12, slept
    assert torch.equal(_bits(ys[True]), _bits(ys[False]))  # the flag changes no bit
