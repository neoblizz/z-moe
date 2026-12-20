"""Tests of the static checks on made-up listings and of the guard on a stand-in for the kernel module.  They run on
the CPU only and need no FlyDSL."""
import os
import subprocess
import sys
import types

import pytest

from zmoe.kernel.checks import guard, halfcopy, ldschk

# A merged argument load (s[4:7] = four kernel-argument dwords), a partial copy (s8, s9), a spill of four lanes of
# which two were never copied, and a reload of lane 3 that is masked to 16 bits: the high half of an address.
STALE = """\t.text
zmoe:
\ts_load_dwordx4 s[4:7], s[0:1], 0x10
\ts_mov_b32 s8, s4
\ts_mov_b32 s9, s5
\ts_mov_b32 s10, 0
\ts_mov_b32 s11, 0
\tv_writelane_b32 v40, s8, 0
\tv_writelane_b32 v40, s9, 1
\tv_writelane_b32 v40, s10, 2
\tv_writelane_b32 v40, s11, 3
\ts_mov_b32 s8, 0
\tv_readlane_b32 s12, v40, 3
\ts_and_b32 s13, s12, 0xffff
\ts_endpgm
.Lfunc_end0:
\t.size\tzmoe, .Lfunc_end0-zmoe
"""
CLEAN = STALE.replace("v_readlane_b32 s12, v40, 3", "v_readlane_b32 s12, v40, 1")  # reloads a lane that was stored
PENDING = "\t.text\nzmoe_plan:\n\tds_read_b32 v1, v0\n\ts_barrier\n\ts_waitcnt lgkmcnt(0)\n\ts_endpgm\n"  # read, then barrier
WAITED = "\t.text\nzmoe_plan:\n\tds_read_b32 v1, v0\n\ts_waitcnt lgkmcnt(0)\n\ts_barrier\n\ts_endpgm\n"


def _write(tmp_path, name, text):
    p = tmp_path / name
    p.write_text(text)
    return str(p)


def test_detector_confirms_a_stale_lane(tmp_path):
    n, groups, stale, uses = halfcopy.analyse(_write(tmp_path, "stale.s", STALE))
    assert (n, groups, stale) == (13, 1, 2)
    conf = halfcopy.confirmed(uses)
    assert len(conf) == 1 and conf[0][0] == 14 and conf[0][1] == "s_and_b32 s13, s12, 0xffff"
    assert halfcopy.confirmed(halfcopy.analyse(_write(tmp_path, "clean.s", CLEAN))[3]) == []


def test_guard_hands_the_detector_every_function_of_a_listing(tmp_path):
    # the limit that the docstring of halfcopy.py states: by itself the detector stops at the end of the first function
    second = STALE.replace("zmoe", "zmoe_plan").replace(".Lfunc_end0", ".Lfunc_end1").replace("\t.text\n", "")
    path = _write(tmp_path, "two.s", CLEAN.replace("zmoe", "zmoe_lock_sort") + second)
    assert halfcopy.confirmed(halfcopy.analyse(path)[3]) == []
    assert guard.kernels_in(path) == (False, 2)  # no compute kernel, two functions
    # the guard reads both, and the line of its finding is a line of the listing: the 13th of a function that
    # starts 17 lines down
    assert [f.split(": ", 1)[1] for f in guard.read_listing(path)] == ["miscompile detector, line 30: s_and_b32 s13, s12, 0xffff"]
    assert sorted(p.name for p in tmp_path.iterdir()) == ["two.s"]  # the per-function files are gone
    assert guard.functions_of(_write(tmp_path, "one.s", CLEAN)) == [str(tmp_path / "one.s")]
    swapped = _write(tmp_path, "swapped.s", STALE.replace("zmoe", "zmoe_lock_sort") + second.replace("v40, 3", "v40, 1"))
    assert [f.split(", line ")[1][:2] for f in guard.read_listing(swapped)] == ["14"]  # a stale use in the first one


def test_lds_check_finds_a_read_pending_at_a_barrier(tmp_path):
    bad, _ = ldschk.check(_write(tmp_path, "pending.s", PENDING), False)
    assert [(rule, line) for rule, line, _, _ in bad] == [("R3", 4)]
    assert ldschk.check(_write(tmp_path, "waited.s", WAITED), False)[0] == []


@pytest.mark.parametrize("module, text, status", [("halfcopy", STALE, 1), ("halfcopy", CLEAN, 0), ("ldschk", PENDING, 1), ("ldschk", WAITED, 0)])
def test_command_line_exit_status(tmp_path, module, text, status):
    r = subprocess.run([sys.executable, "-m", f"zmoe.kernel.checks.{module}", _write(tmp_path, "k.s", text)], capture_output=True, text=True)
    assert r.returncode == status, r.stdout + r.stderr


class _Cfg:
    """Stands in for ZMoeConfig.  The guard reads repr() and w_dtype
    of a configuration."""

    def __init__(self, name, w_dtype="fp4"):
        self.name, self.w_dtype = name, w_dtype

    def __repr__(self):
        return f"_Cfg({self.name!r}, {self.w_dtype!r})"


def _kernel(listings):
    """Stands in for zmoe.kernel.zmoe.  compile_only writes the listings of a build as FlyDSL does,
    that is, into FLYDSL_DUMP_DIR/<kernel>/15_final_isa.s and only while FLYDSL_DEBUG_DUMP_ASM is 1."""
    mod = types.SimpleNamespace(__name__="stand_in", launches=[], dumps=[])

    def compile_only(cfg):
        mod.compile_zmoe(cfg)  # as the kernel's compile_only does: through the module's own entry points
        mod.compile_plan_tail(cfg)
        mod.dumps.append((os.environ.get("FLYDSL_DEBUG_DUMP_ASM"), os.environ.get("FLYDSL_DUMP_DIR")))
        if os.environ.get("FLYDSL_DEBUG_DUMP_ASM") == "1":
            for kernel, text in listings.get(cfg.name, {}).items():
                d = os.path.join(os.environ["FLYDSL_DUMP_DIR"], kernel)
                os.makedirs(d, exist_ok=True)
                with open(os.path.join(d, "15_final_isa.s"), "w") as fh:
                    fh.write(text)

    mod.compile_only = compile_only
    mod.compile_zmoe = lambda cfg: mod.launches.append(("zmoe", cfg.name)) or "compute"
    mod.compile_plan_tail = lambda cfg, model=None, one=False: mod.launches.append(("plan", cfg.name, one)) or "plan"
    mod.compile_lock_sort = lambda cfg, model=None, parts=False: "lock"
    return mod


@pytest.fixture
def stand_in(monkeypatch, tmp_path):
    monkeypatch.setattr(guard, "_root", [str(tmp_path)])  # the listings of this test go under pytest's directory
    monkeypatch.delenv("ZMOE_SKIP_CHECKS", raising=False)
    monkeypatch.delenv("ZMOE_CHECKS_LOG", raising=False)
    monkeypatch.setenv("FLYDSL_DUMP_DIR", "the-callers-own")
    monkeypatch.delenv("FLYDSL_DEBUG_DUMP_ASM", raising=False)
    saved = dict(guard.verdicts)
    guard.verdicts.clear()
    mod = _kernel({"clean": {"zmoe": CLEAN, "zmoe_plan": WAITED}, "miscompiled": {"zmoe": STALE, "zmoe_plan": WAITED},
                   "racy": {"zmoe": CLEAN, "zmoe_plan": PENDING}, "cached": {}, "plan only": {"zmoe_plan": WAITED}})
    guard.wrap(mod)
    yield mod
    guard.uninstall()
    guard.verdicts.clear()
    guard.verdicts.update(saved)


def test_guard_passes_a_clean_build_and_restores_the_environment(stand_in):
    cfg = _Cfg("clean")
    assert stand_in.compile_zmoe(cfg) == "compute" and stand_in.compile_plan_tail(cfg, one=True) == "plan"
    v = dict(guard.verdicts[repr(cfg)])
    assert 0 <= v.pop("seconds") < 60  # what the check took
    assert v == dict(verdict="clean", listings=2, functions=2, findings=[], dir=None)
    assert len(stand_in.dumps) == 1 and stand_in.dumps[0][0] == "1" and stand_in.dumps[0][1] != "the-callers-own"  # one check
    assert not os.path.exists(stand_in.dumps[0][1])  # the listings of a clean build are removed
    assert os.environ["FLYDSL_DUMP_DIR"] == "the-callers-own" and "FLYDSL_DEBUG_DUMP_ASM" not in os.environ


@pytest.mark.parametrize("name, word", [("miscompiled", "miscompile detector, line 14"), ("racy", "LDS check, rule R3, line 4")])
def test_guard_refuses_a_flagged_build_every_time(stand_in, name, word):
    cfg = _Cfg(name)
    for entry in (stand_in.compile_zmoe, stand_in.compile_plan_tail, stand_in.compile_lock_sort, stand_in.compile_zmoe):
        with pytest.raises(RuntimeError, match="is not launched") as e:
            entry(cfg)
        assert word in str(e.value)
    v = guard.verdicts[repr(cfg)]
    assert v["verdict"] == "FLAGGED" and len(stand_in.dumps) == 1 and os.path.isdir(v["dir"])  # checked once, listings kept
    # the only requests that reached the kernel's functions are those of the guard's own compile_only
    assert stand_in.launches == [("zmoe", name), ("plan", name, False)]


def test_only_compile_zmoe_starts_a_check(stand_in):
    cfg = _Cfg("miscompiled")
    assert stand_in.compile_plan_tail(cfg) == "plan" and stand_in.compile_lock_sort(cfg) == "lock"  # a plan kernel on its own
    assert guard.verdicts == {} and stand_in.dumps == []
    with pytest.raises(RuntimeError):
        stand_in.compile_zmoe(cfg)
    with pytest.raises(RuntimeError):
        stand_in.compile_plan_tail(cfg)  # refused from now on


@pytest.mark.parametrize("name, listings", [("cached", 0), ("plan only", 1)])
def test_guard_says_cached_when_the_compute_kernel_wrote_no_listing(stand_in, name, listings):
    cfg = _Cfg(name)
    assert stand_in.compile_zmoe(cfg) == "compute"  # launched unchecked: the limit the docstring states
    v = guard.verdicts[repr(cfg)]
    assert (v["verdict"], v["listings"], v["findings"]) == ("cached", listings, [])


def test_skip_switch_and_idempotence(stand_in, monkeypatch):
    first = stand_in.compile_zmoe
    guard.wrap(stand_in)
    assert stand_in.compile_zmoe is first  # wrapped once
    monkeypatch.setenv("ZMOE_SKIP_CHECKS", "1")
    assert stand_in.compile_zmoe(_Cfg("miscompiled")) == "compute" and guard.verdicts == {} and stand_in.dumps == []
    monkeypatch.delenv("ZMOE_SKIP_CHECKS")
    with pytest.raises(RuntimeError):
        stand_in.compile_zmoe(_Cfg("miscompiled"))


def test_guard_wraps_an_entry_point_in_every_module_that_holds_it(stand_in, monkeypatch):
    # The kernel is several modules (PARTS), and a caller finds an entry point in the module it is written in.
    guard.uninstall()
    own = stand_in.compile_lock_sort
    part = types.SimpleNamespace(__name__="part", compile_lock_sort=own)
    part.launcher = lambda cfg: part.compile_lock_sort(cfg)  # A function of the part finds the name in the part.
    stand_in.PARTS = (types.SimpleNamespace(__name__="holds none"), part)
    monkeypatch.setitem(sys.modules, "zmoe.kernel.zmoe", stand_in)
    assert not guard.installed()
    guard.wrap(stand_in)
    guard.wrap(stand_in)  # A second call changes nothing.
    assert part.compile_lock_sort is stand_in.compile_lock_sort is not own and guard.installed()  # Both hold one guarded function.
    cfg = _Cfg("miscompiled")
    assert part.launcher(cfg) == "lock" and guard.verdicts == {}  # Only compile_zmoe starts a check.
    with pytest.raises(RuntimeError, match="is not launched"):
        stand_in.compile_zmoe(cfg)
    with pytest.raises(RuntimeError, match="is not launched"):
        part.launcher(cfg)  # The request is refused inside the part too.
    part.compile_lock_sort = own  # The part holds the kernel's own function again, so the guard is not in effect.
    assert not guard.installed()
    guard.wrap(stand_in)
    assert guard.installed() and part.compile_lock_sort is not own
    guard.uninstall()
    assert part.compile_lock_sort is own and stand_in.compile_lock_sort is own


def test_rule_r2_only_on_the_compute_kernel_of_an_mxfp4_build(tmp_path):
    # a load into a chunk buffer (no `nt`) with an operand read pending: R2 for an MXFP4 compute kernel, nothing else
    body = ("\tds_read_b128 v[1:4], v0 offset:256\n\tbuffer_load_dword v5, s[4:7], 0 lds\n\ts_waitcnt lgkmcnt(0)\n"
            "\tv_mfma_f32_16x16x32_bf16 a[0:15], v[6:9], v[1:4], a[0:15]\n\ts_endpgm\n")
    compute, plan = _write(tmp_path, "c.s", "zmoe:\n" + body), _write(tmp_path, "p.s", "zmoe_plan:\n" + body)
    assert [f.split(": ")[1] for f in guard.read_listing(compute, fp4=True)] == ["LDS check, rule R2, line 3"]
    assert guard.read_listing(compute, fp4=False) == [] and guard.read_listing(plan, fp4=True) == []
