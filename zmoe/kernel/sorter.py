"""This module provides FlyDSL's moe_sorting_flydsl with one barrier added, which is the sorter that Z-MoE plans with
above 256 tokens.

The module reads the source of FlyDSL's own sorter (kernels/moe/moe_sorting_kernel.py of the FlyDSL checkout) at run
time, inserts one statement (a barrier), renames the kernel, writes the result to a private temporary directory and
imports it from there as a module of its own.  No FlyDSL source is copied into this repository apart from the two
anchor lines below, and FlyDSL's file is not modified.  The anchor text must match exactly once.  When it does not
(FlyDSL changed its sorter), the module warns and falls back to FlyDSL's sorter as it is, and `fixed` is False.

The barrier is needed in the sorter's P23 kernel (prefix sum of the expert counts, then the scatter of the rows of
expert `block id`), which keeps the prefix sum in LDS, cumsum[0 .. E].  Every lane reads cumsum[my_expert] and
cumsum[my_expert + 1] (the range of its expert's rows) and then, with no barrier in between, every lane stores its
local expert index to cumsum[lane] for the next step.  The lane that owns slot my_expert (or my_expert + 1) is in one
of the workgroup's four wavefronts, and a wavefront that is behind it reads the overwritten slot and scatters its rows
from a wrong start.  On an idle GPU the four wavefronts of a workgroup run in step, so the read always wins.  We saw 0
wrong plans in every run we made there.  When another process's wavefronts share the compute unit, the four wavefronts
do not run in step.  In a measurement on the first system, with the sorter alone next to the baseline in a second
process, 10 to 45 % of the calls left rows in another expert's tile, missing or twice, with the expert mesh and the
counts right in every one of them.  A Z-MoE call planned that way returns a wrong y with status 0
(docs/03-the-kernel.md).

The fix is one s_barrier behind the two reads.  It cannot change the sorter's output (the same instructions and one
more synchronization point), so the plan and y are bit-equal on an idle GPU.  The patched source is imported from a
directory that only this user can write (_private_dir), and the file there is rewritten unless its content is exactly
the patched source.
"""

from __future__ import annotations

import hashlib
import importlib.util
import os
import stat
import sys
import tempfile
import warnings

ANCHOR = """            my_start = _lds_load_raw(cumsum_mr, my_expert)
            my_end = _lds_load_raw(cumsum_mr, my_expert + c_one)
"""
FIX = ANCHOR + """            gpu.barrier()  # Z-MoE: every wavefront has read its range before a lane overwrites cumsum[]
"""
_MOD = None
fixed = None  # True: the patched copy is in use; False: the anchor was not found, FlyDSL's sorter is used as it is


def _private_dir():
    """A directory only this user can write.  It is <tmp>/zmoe-sorter-<uid> with mode 0700, owned by this user and not
    a symlink.  Anything else there (made by someone else, or group / world writable and not fixable) is not used, and
    a fresh mkdtemp directory is used instead.  (A module imported from a predictable path that others can write could
    be replaced by another user of the machine.)"""
    d = os.path.join(tempfile.gettempdir(), f"zmoe-sorter-{os.getuid()}")
    try:
        os.mkdir(d, 0o700)
    except FileExistsError:
        pass
    try:
        st = os.lstat(d)
        if stat.S_ISDIR(st.st_mode) and st.st_uid == os.getuid():
            if st.st_mode & 0o077:
                os.chmod(d, 0o700)
                st = os.lstat(d)
            if not st.st_mode & 0o077:
                return d
    except OSError:
        pass
    return tempfile.mkdtemp(prefix="zmoe-sorter-")  # 0700 by construction


def module():
    """The sorter module to plan with.  It is the patched copy or, when the anchor is not found,
    FlyDSL's module as it is."""
    global _MOD, fixed
    if _MOD is not None:
        return _MOD
    import kernels.moe.moe_sorting_kernel as up

    src = open(up.__file__).read()
    if src.count(ANCHOR) != 1 or "p23_kernel_zfix" in src:
        warnings.warn("Z-MoE: the in-tree sorter does not have the expected P23 code; using it unpatched "
                      "(its output can be wrong when the GPU is shared with another process)")
        _MOD, fixed = up, False
        return _MOD
    src = src.replace(ANCHOR, FIX).replace("p23_kernel", "p23_kernel_zfix")
    name = "zmoe_sorter_" + hashlib.sha1(src.encode()).hexdigest()[:12]
    path = os.path.join(_private_dir(), name + ".py")
    try:
        same = open(path).read() == src  # never import a file whose content is not exactly the patched source
    except OSError:
        same = False
    if not same:
        tmp = f"{path}.{os.getpid()}"
        with open(tmp, "w") as f:
            f.write(src)
        os.replace(tmp, path)  # atomic: another process importing the same file sees all of it or nothing
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    _MOD, fixed = mod, True
    return _MOD


def sort(*args, in_tree=False, **kw):
    """moe_sorting_flydsl(...) of the patched copy (in_tree=True: of FlyDSL's module as it is)."""
    if in_tree:
        from kernels.moe.moe_sorting_kernel import moe_sorting_flydsl

        return moe_sorting_flydsl(*args, **kw)
    return module().moe_sorting_flydsl(*args, **kw)
