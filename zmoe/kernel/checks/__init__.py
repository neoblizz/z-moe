"""This package holds the static checks of a build, which read the final ISA of a kernel and decide whether the
build may be launched.

    halfcopy.py    the miscompile detector: a kernel argument that comes back from a spill slot it was never stored
                   to (LLVM issue llvm/llvm-project#225054; compiler_patches/README.md)
    ldschk.py      the static LDS check: an LDS read that an asynchronous load into LDS can overtake
    guard.py       install(): no build is launched before both have read its final ISA
    lanecheck.py   the same compiler defect seen in machine IR; used with compiler_patches/, not by the guard

halfcopy, ldschk and lanecheck are plain Python and run without a GPU and without FlyDSL:

    python -m zmoe.kernel.checks.halfcopy FILE.s [FILE.s ...]            exit status 1 on a confirmed finding
    python -m zmoe.kernel.checks.ldschk FILE.s [--fp4] [-v]              exit status 1 on a violation

This package imports nothing by itself, so import the module you need.
"""
