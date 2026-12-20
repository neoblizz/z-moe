"""This module installs the guard, which keeps a build from being launched before the two static checks have read
its final ISA.

    from zmoe.kernel.checks import guard
    guard.install()          # no argument, idempotent; needs FlyDSL, because it imports zmoe.kernel.zmoe

install() wraps the three compile entry points of zmoe.kernel.zmoe, which are compile_zmoe, compile_plan_tail and
compile_lock_sort.  A caller finds an entry point in the module it is written in, so install() puts the same guarded
function into zmoe.kernel.zmoe and into every module of its PARTS that holds the name (compute.py and plan_kernels.py,
where the three are defined and where compile_plan_tail asks for compile_lock_sort).  A build starts at compile_zmoe,
because ZMoe asks it first, before any plan kernel.  The first time compile_zmoe is asked for a configuration, the
guard compiles the kernels of that build WITHOUT launching them (with compile_only, which compiles the compute kernel
and the plan kernels) and has FlyDSL write their final ISA into a private temporary directory.  It reads every listing
with the miscompile detector (halfcopy.py), one function at a time, and with the static LDS check (ldschk.py,
applying rule R2 only to the compute kernel of an MXFP4 build).  A build with a finding is FLAGGED.  All three entry
points then raise RuntimeError for its configuration, at this request and at every later one, so nothing can launch
it.  The listings of a flagged build stay on disk and the error names their directory.

ZMOE_SKIP_CHECKS=1 in the environment switches the guard off, and every request then passes through unchecked.

The guard is on by default because of two failures whose causes both show in the final ISA.  An LLVM
register-allocator defect (llvm/llvm-project#225054, see compiler_patches/README.md) made two builds of this kernel
fault, and an LDS read that an asynchronous load overtook gave results a few ulp off with status 0 next to a second
process on the GPU.  A build that either check flags can fault or return wrong numbers on a GPU that other people use,
so it must not start.

The guard costs one more compile per build and process.  FlyDSL keeps a launched build in its disk cache, but the
check compile never comes from there (limit 1 below), so every process reads every build it uses.  The times below
were measured on one MI355X of system B on day 9, with the builds already in the disk cache.  The first call of a
small layer (H 256, I 256, 16-row build) took 6.5 s with bf16 weights and 11.6 s with MXFP4 weights.  With
ZMOE_SKIP_CHECKS=1 it took 1.2 s and 1.6 s.  At DeepSeek-V3's shape the check of one of the seven default builds took
7 to 49 s and that of a build of fast=True 13 to 58 s, in a run that only compiled the builds, one after the other.
Where its weights need no channel exponents, a layer with fast=True makes one build more than it launches, namely the
build that holds the channel tables.  The guard reads that one too, so the first call above the fast line waited for
two checks.  At 4,096 tokens of DeepSeek-V3's shape that call took 135 s.  Without fast it took 53 to 62 s, and with
ZMOE_SKIP_CHECKS=1 it took 4.7 s.  `seconds` in a verdict is what the check of that build took.

The guard has two known limits.
  1. The guard judges listings, and a kernel that comes out of FlyDSL's disk cache writes none.  A build whose check
     compile wrote no listing of the compute kernel gets the verdict "cached" and is launched unchecked.  At the
     FlyDSL commit this repository pins, the switch that writes the listing also keeps the compile out of the disk
     cache, so the check compile is always a fresh one.  On the device, with the disk cache full, no build got
     that verdict.  With another FlyDSL, give a run that must check everything a fresh FLYDSL_RUNTIME_CACHE_DIR
     and look for "cached" in `verdicts`.
  2. FlyDSL writes the listing by generating the code a second time from the same module, so the guard reads that
     listing, not the binary that is loaded.

FlyDSL prints one line per listing it writes, and the guard keeps those lines off stdout and passes on whatever else
the compile printed.  A listing can hold more than one function (the lock sorter and the plan tail of a 64-row build
of fast=True share one).  The detector by itself stops at the end of the first function, so the guard hands it every
function as a listing of its own, and `functions` in a verdict counts them.  FlyDSL's run-only mode
(FLYDSL_RUNTIME_RUN_ONLY=1) cannot write a listing, so set ZMOE_SKIP_CHECKS=1 there.

Three kinds of kernel are not read.  The kernels the sorter launches are FlyDSL's own (sorter.py adds one barrier to
one of them), and compile_only does not compile them.  A plan kernel that is compiled on its own, for a configuration
that compile_zmoe was never asked for, starts no check.  A kernel made with the debug arguments of the entry points
is not the one that compile_only compiles.

`verdicts` maps repr(configuration) to a dict with the keys verdict ("clean", "FLAGGED" or "cached"), listings (files
read), functions (functions the detector read in them), findings (one line of text each), dir (where the listings of
a flagged build are) and seconds.  With ZMOE_CHECKS_LOG=FILE every verdict is also appended to FILE."""
import atexit
import contextlib
import glob
import io
import os
import re
import shutil
import sys
import tempfile
import time
from functools import wraps

from zmoe.kernel.checks import halfcopy, ldschk

ENTRY_POINTS = ("compile_zmoe", "compile_plan_tail", "compile_lock_sort")  # all refuse a flagged configuration
TRIGGER = "compile_zmoe"  # ... and this one has an unknown configuration checked first
DUMP_ENV = ("FLYDSL_DEBUG_DUMP_ASM", "FLYDSL_DUMP_DIR")  # FlyDSL: write only the final ISA of a compile, and where
FUNC_END = re.compile(r"^\s*\.size\s+\S+,\s*\.Lfunc_end\d+-", re.M)  # one per function of a listing

verdicts = {}  # repr(configuration) -> dict(verdict, listings, functions, findings, dir, seconds)
_orig = []  # (module, entry point name, the function install() replaced): uninstall puts them back
_busy = [False]  # the guard's own compile_only is running: its requests go straight to the kernel's functions
_root = [None]  # the private directory of the listings, made at the first check


def skipped():
    """ZMOE_SKIP_CHECKS is 1 (or true, yes, on), so the guard passes every request through."""
    return os.environ.get("ZMOE_SKIP_CHECKS", "").strip().lower() in ("1", "true", "yes", "on")


def kernels_in(path):
    """One final ISA listing -> (it holds the compute kernel, the number of functions in it).  The compute kernel's
    label is `zmoe`, the labels of the plan kernels start with `zmoe_plan`, and a sorter kernel has neither."""
    txt = open(path).read()
    compute = bool(re.search(r"^zmoe", txt, re.M)) and not re.search(r"^zmoe_plan", txt, re.M)
    return compute, max(1, len(FUNC_END.findall(txt)))


def functions_of(path):
    """One final ISA listing -> its functions as listings of their own.  The result is [path] for a listing of one
    function, and otherwise a file per function next to it.  The lines in front of the function are left empty
    there, so a line number in a finding is a line of the listing."""
    lines = open(path).read().split("\n")
    ends = [i for i, line in enumerate(lines) if FUNC_END.match(line)]
    if len(ends) < 2:
        return [path]
    parts, start = [], 0
    for k, end in enumerate(ends):
        parts.append(f"{path}.function{k}")
        with open(parts[-1], "w") as fh:
            fh.write("\n" * start + "\n".join(lines[start : end + 1]) + "\n")
        start = end + 1
    return parts


def read_listing(path, fp4=False):
    """Both checks on one final ISA listing -> its findings, one line of text each (none: the listing is clean).
    fp4: the listing belongs to an MXFP4 build, so rule R2 of the LDS check applies to its compute kernel."""
    name = os.path.basename(os.path.dirname(path)) or os.path.basename(path)
    found = []
    for part in functions_of(path):  # the detector reads one function: give it each
        found += [f"{name}: miscompile detector, line {u[0]}: {u[1]}" for u in halfcopy.confirmed(halfcopy.analyse(part)[3])]
        if part != path:
            os.remove(part)
    r2 = bool(fp4) and kernels_in(path)[0]
    found += [f"{name}: LDS check, rule {rule}, line {ln}: {x}" for rule, ln, x, _ in ldschk.check(path, r2)[0]]
    return found


def _echo(text):
    """What a check compile printed, without the lines in which FlyDSL announces a listing."""
    kept = [line for line in text.splitlines() if not line.startswith("[flydsl.compile]")]
    if kept:
        print("\n".join(kept))


def _tidy(root):
    """At exit, remove the directory of the listings when nothing is left in it (a flagged build's listings stay)."""
    try:
        os.rmdir(root)
    except OSError:
        pass


def check_build(mod, cfg):
    """Compile the kernels of one build without a launch and read their listings -> its entry for `verdicts`.
    mod: the kernel module (zmoe.kernel.zmoe); cfg: a ZMoeConfig.  The two FlyDSL switches are set for the time of
    the compile only and put back afterwards, so no other compile of the process writes a listing."""
    if _root[0] is None:
        _root[0] = tempfile.mkdtemp(prefix="zmoe-checks-")
        atexit.register(_tidy, _root[0])
    d = tempfile.mkdtemp(prefix="build-", dir=_root[0])
    start = time.perf_counter()
    before = {k: os.environ.get(k) for k in DUMP_ENV}
    os.environ.update(FLYDSL_DEBUG_DUMP_ASM="1", FLYDSL_DUMP_DIR=d)
    _busy[0] = True
    printed = io.StringIO()
    try:
        with contextlib.redirect_stdout(printed):
            mod.compile_only(cfg)
    except BaseException:
        shutil.rmtree(d, ignore_errors=True)
        raise
    finally:
        _busy[0] = False
        _echo(printed.getvalue())
        for k, v in before.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    files = sorted(glob.glob(os.path.join(d, "**", "*.s"), recursive=True))
    fp4 = getattr(cfg, "w_dtype", "bf16") == "fp4"
    found = [x for f in files for x in read_listing(f, fp4)]
    kinds = [kernels_in(f) for f in files]
    if not found:
        shutil.rmtree(d, ignore_errors=True)
    verdict = "FLAGGED" if found else "clean" if any(compute for compute, _ in kinds) else "cached"
    return dict(verdict=verdict, listings=len(files), functions=sum(n for _, n in kinds), findings=found, dir=d if found else None,
                seconds=round(time.perf_counter() - start, 1))


def _guarded(mod, orig, trigger):
    @wraps(orig)
    def entry(cfg, *args, **kw):
        if _busy[0] or skipped():
            return orig(cfg, *args, **kw)
        key = repr(cfg)
        v = verdicts.get(key)
        if v is None and not trigger:
            return orig(cfg, *args, **kw)
        if v is None:
            v = verdicts[key] = check_build(mod, cfg)
            log = os.environ.get("ZMOE_CHECKS_LOG")
            if log:
                with open(log, "a") as fh:
                    fh.write(f"{v['verdict']} | listings {v['listings']} | functions {v['functions']} | {v['seconds']} s | {key}\n")
        if v["findings"]:
            raise RuntimeError(
                f"Z-MoE static checks: this build is flagged and is not launched ({len(v['findings'])} findings; the first: "
                f"{v['findings'][0]}).  Its listings are in {v['dir']}.  Build: {key}"
            )
        return orig(cfg, *args, **kw)

    entry._zmoe_guard = True
    return entry


def _holders(mod):
    """Return the pairs (module, entry point) at which a caller can find an entry point of the kernel module `mod`.
    The module itself holds all three, and a module of its PARTS counts for every entry point it holds."""
    parts = getattr(mod, "PARTS", ())
    return [(mod, name) for name in ENTRY_POINTS] + [(m, name) for m in parts for name in ENTRY_POINTS if hasattr(m, name)]


def wrap(mod):
    """This is install() for a given kernel module.  It replaces the module's compile entry points by guarded ones.
    A name is replaced in the module and in every module of its PARTS that holds it, and the modules that hold one
    function get one guarded function.  The call is idempotent."""
    made = {}
    for m, name in _holders(mod):
        fn = getattr(m, name)
        if not getattr(fn, "_zmoe_guard", False):
            if (name, id(fn)) not in made:
                made[name, id(fn)] = _guarded(mod, fn, name == TRIGGER)
            _orig.append((m, name, fn))
            setattr(m, name, made[name, id(fn)])


def install():
    """Guard every build of zmoe.kernel.zmoe from now on (see the module docstring).
    The call is idempotent and needs FlyDSL."""
    from zmoe.kernel import zmoe as kernel

    wrap(kernel)


def installed():
    """install() has been called and is in effect in every module that holds an entry point (False where the kernel
    module was never imported)."""
    mod = sys.modules.get("zmoe.kernel.zmoe")
    return mod is not None and all(getattr(getattr(m, name, None), "_zmoe_guard", False) for m, name in _holders(mod))


def uninstall():
    """Put the kernel's own compile entry points back (for tests).  `verdicts` is kept."""
    for mod, name, fn in _orig:
        setattr(mod, name, fn)
    del _orig[:]
