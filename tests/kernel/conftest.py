"""Setup of the kernel's tests.  README.md in this directory has the table of files, markers and switches.

Markers.  `gpu`: the test needs the kernel (an MI355X and FlyDSL).  `controls`: the test launches a build with a
barrier, a wait or a check left out on purpose; it is skipped unless pytest gets --controls.  A build like that can
fault or hang a GPU, so run it only on a GPU that nobody else uses.  `two_process`: the test starts a second process on
the GPU of the run; it is skipped unless pytest gets --two-process.  `pins_default(field, ...)`: the test asserts the
default value of these ZMoeConfig fields and is skipped when ZMOE_LEVERS or ZMOE_KBYTES forces one of them.

Where the kernel cannot run, the test files of this directory that import it are reported as skipped and are not
imported.

Environment switches (all optional).

ZMOE_LEVERS=<field>[,<field>...]: every ZMoeConfig and ZMoeOp a test makes gets the listed fields set to True unless
the test names the field itself.  A lever that a configuration cannot take (an assertion of ZMoeConfig) is dropped
for that configuration: as few as it needs, the last listed first.  A ZMoeOp has no configuration yet, so the same
exclusions are applied there by name.  The tests' acceptance stays as it is, so tests that pin the default build are
expected to fail in such a run.

ZMOE_KBYTES=gate1|gate|1: the same for ZMoeConfig.kbytes, a lever with a value.

ZMOE_POISON=ff|nan|one|rand: every tensor torch.empty hands out on the GPU is filled first (support/poison.py).

ZMOE_ISA_GUARD=1: no build is launched before the miscompile detector and the static LDS check have read its final
ISA (zmoe.kernel.checks.guard).  It costs one more compile per build and process.  A few tests launch builds that are
only covered this way and are skipped without the switch.

ZMOE_SHARED_OK=1: do not take the lock of the GPU (support/session.py).
"""
import dataclasses
import itertools
import os
import re

import pytest

import zmoe

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
AVAILABLE, WHY = zmoe.kernel_available()
LEVERS = [f for f in os.environ.get("ZMOE_LEVERS", "").split(",") if f]
KBYTES = os.environ.get("ZMOE_KBYTES", "")
NEEDS_KERNEL = re.compile(r"^(?:from|import) +(?:zmoe\.kernel(?:\.(?!checks\b)\w+)? +import|support\b|goal_matrix\b|test_\w+)", re.M)
CONTROLS = "launches a build with a barrier, a wait or a check left out on purpose"
TWO_PROCESS = "starts a second process on the GPU of the run"


def _switches():
    """Apply the environment switches to the kernel's classes.  Called once, where the kernel can be imported."""
    from zmoe.kernel import op as ZO
    from zmoe.kernel import zmoe as ZK

    how = os.environ.get("ZMOE_POISON", "")
    if how:
        from support import poison

        poison.install(how)

    if os.environ.get("ZMOE_ISA_GUARD") == "1":
        from zmoe.kernel.checks import guard

        guard.install()

    names = {f.name for f in dataclasses.fields(ZK.ZMoeConfig)}
    if LEVERS:
        assert all(f in names for f in LEVERS), LEVERS
        _init = ZK.ZMoeConfig.__init__

        def _lever_init(self, *a, **kw):
            if len(kw) + len(a) >= len(names):  # dataclasses.replace: every field is given
                return _init(self, *a, **kw)
            add = [f for f in LEVERS if f not in kw]
            if any(kw.get(f) for f in ZO.SLAB_FLAGS):  # the test picked a slab format
                add = [f for f in add if f not in ZO.SLAB_FLAGS]
            for r in range(len(add) + 1):  # drop as few levers as the configuration needs, the last listed first
                for drop in sorted(itertools.combinations(range(len(add)), r), key=lambda c: [-i for i in c]):
                    try:
                        return _init(self, *a, **kw, **{f: True for i, f in enumerate(add) if i not in drop})
                    except AssertionError:
                        if r == len(add):
                            raise

        ZK.ZMoeConfig.__init__ = _lever_init
        _op_init = ZO.ZMoeOp.__init__

        def _lever_op_init(self, *a, **kw):
            add = [f for f in LEVERS if f not in kw and not (f in ZO.SLAB_FLAGS and any(kw.get(x) for x in ZO.SLAB_FLAGS))]
            if "fit_on" in add and (kw.get("chain_on") or "chain_on" in add[: add.index("fit_on")]):
                add.remove("fit_on")
            if "chain_on" in add and (kw.get("fit_on") or "fit_on" in add[: add.index("chain_on")]):
                add.remove("chain_on")
            for o in ("chain_on", "fit_on", "bal_on"):  # lock_on: not with these (an assertion of ZMoeConfig: other plan tails)
                if "lock_on" in add and (kw.get(o) or o in add[: add.index("lock_on")]):
                    add.remove("lock_on")
                if o in add and (kw.get("lock_on") or "lock_on" in add[: add.index(o)]):
                    add.remove(o)
            return _op_init(self, *a, **kw, **{f: True for f in add})

        ZO.ZMoeOp.__init__ = _lever_op_init

    if KBYTES:
        assert KBYTES in ("gate1", "gate", "1", "True"), KBYTES
        value = True if KBYTES in ("1", "True") else KBYTES
        _kb_init = ZK.ZMoeConfig.__init__

        def _kbytes_init(self, *a, **kw):
            if "kbytes" in kw or len(kw) + len(a) >= len(names):  # the test names the field / dataclasses.replace
                return _kb_init(self, *a, **kw)
            try:
                return _kb_init(self, *a, **kw, kbytes=value)
            except AssertionError:  # a configuration that cannot take it, or one that is wrong anyway: raised again below
                return _kb_init(self, *a, **kw)

        ZK.ZMoeConfig.__init__ = _kbytes_init


if AVAILABLE:
    # processes that the tests start (compile-only children, second sessions) import zmoe from this checkout
    os.environ["PYTHONPATH"] = os.pathsep.join([ROOT] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p])
    _switches()


def pytest_addoption(parser):
    for name, what in (("--controls", f"run the tests marked controls: each {CONTROLS}"), ("--two-process", f"run the tests marked two_process: each {TWO_PROCESS}")):
        try:
            parser.addoption(name, action="store_true", default=False, help=what)
        except ValueError:  # registered by another conftest
            pass


def pytest_configure(config):
    config.addinivalue_line("markers", f"controls: {CONTROLS}; skipped unless --controls is given")
    config.addinivalue_line("markers", f"two_process: {TWO_PROCESS}; skipped unless --two-process is given")
    config.addinivalue_line("markers", "pins_default(field, ...): asserts the default value of these ZMoeConfig fields; skipped when ZMOE_LEVERS or ZMOE_KBYTES forces one of them")
    if AVAILABLE and not config.option.collectonly:
        from support import session

        session.take_gpu_lock()


class _NotHere(pytest.Module):
    """A test file that imports the kernel, on a machine where the kernel cannot run: one skip, no import."""

    def collect(self):
        raise pytest.skip.Exception(f"the kernel cannot run here: {WHY}")


def pytest_pycollect_makemodule(module_path, parent):
    if not AVAILABLE and NEEDS_KERNEL.search(module_path.read_text(encoding="utf-8")):
        return _NotHere.from_parent(parent, path=module_path)


def pytest_collection_modifyitems(config, items):
    controls, two = config.getoption("--controls", default=False), config.getoption("--two-process", default=False)
    for it in items:
        if it.get_closest_marker("controls") and not controls:
            it.add_marker(pytest.mark.skip(reason=f"a control ({CONTROLS}): run it with --controls on a GPU that nobody else uses"))
        if it.get_closest_marker("two_process") and not two:
            it.add_marker(pytest.mark.skip(reason=f"two processes ({TWO_PROCESS}): run it with --two-process on a GPU that nobody else uses"))
        forced = [f for m in it.iter_markers("pins_default") for f in m.args if f in LEVERS or (f == "kbytes" and KBYTES)]
        if forced:
            it.add_marker(pytest.mark.skip(reason=f"asserts the default value of {', '.join(forced)}, which ZMOE_LEVERS / ZMOE_KBYTES forces on in this run"))
