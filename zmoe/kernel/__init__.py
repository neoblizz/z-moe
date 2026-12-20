"""This subpackage holds the Z-MoE kernel, which is the FlyDSL source of the compute kernel and the plan kernels
together with the host op that launches them.

It is the GPU side of the repository.  zmoe.kernel.zmoe (with config, compute and plan_kernels, which it imports)
and zmoe.kernel.op need FlyDSL to import (a source checkout of github.com/ROCm/FlyDSL at
c9220c476479b87b2cfcd5fac37878896a23be17, with its `kernels` package on PYTHONPATH, see docs/05-using-it.md) and an
AMD Instinct MI355X (gfx950, 256 compute units on 8 XCDs) to run.  Importing zmoe.kernel itself imports nothing, and
the rest of the `zmoe` package works with CPU torch alone.

    zmoe.py     the host class ZMoe (one build, one tile height); every name of the three modules below can be
                imported from it
    config.py   the constants and ZMoeConfig
    compute.py  the compute kernel
    plan_kernels.py
                the plan kernels
    op.py       ZMoeOp: picks the tile height per call and holds one ZMoe per height
    cut.py      the cut in integer arithmetic, shared by the plan kernel and its host mirror; no FlyDSL import
    sorter.py   FlyDSL's sorter with one barrier added
    dsl.py      raw loads and stores, LDS helpers, the clock
    ktime.py    timestamps per workgroup, taken inside the kernel (debug builds)
    ref.py      the fp64 reference of the formula with split gate / up weights
    checks/     static checks of a build's final ISA; checks/guard.py runs them before the first launch of a build

The kernel compiles to the instructions that were measured.  Against the measured source, comments and docstrings
were rewritten, one constant of a cost model that only the tests use (cut.model_physical) is written as its value, the
one source file was split into the modules above, and the switches of experiments that no build uses were removed.
None of that changes the final instruction listing of a build of the default op or of the fast variant.
benchmarks/check_build.py prints the md5 of each listing, and benchmarks/README.md has the values.
Callers start from zmoe.MoEFFN or zmoe.moe_ffn (docs/05-using-it.md), and ZMoeOp is the layer below them.  The torch
layer installs the guard before it makes its first build.  ZMoeOp and ZMoe do not, so when you use them directly,
call zmoe.kernel.checks.guard.install() first.
"""
