"""This module determines whether a call runs on the FlyDSL kernel on an MI355X or on the
plain-torch reference.

Nothing in this module imports FlyDSL until `kernel_op` builds an op, so `import zmoe` and the
reference work on a machine that has only torch.
"""

from __future__ import annotations

import functools
import importlib.util
import os
from collections.abc import Callable

import torch
from torch import Tensor

ARCH = "gfx950"  # the architecture name of AMD Instinct MI355X
FLYDSL_FILES = (("common", "act.py"), ("moe", "moe_sorting_kernel.py"))  # what the kernel takes from FlyDSL's `kernels`


def kernel_available(device: torch.device | str | int | None = None) -> tuple[bool, str]:
    """Return whether the kernel can run on `device` (the current GPU by default), as (True, "")
    or (False, why not).

    The kernel needs three things: a GPU of architecture gfx950 under a ROCm build of torch, the
    `flydsl` package, and FlyDSL's `kernels` package. The last one is part of a FlyDSL source
    checkout, and the wheel does not contain it, so put the root of the checkout on PYTHONPATH.
    The MI350X reports gfx950 as well. Correctness tests ran there, and the timings of record
    are from the MI355X. docs/05-using-it.md lists the versions.
    """
    if not torch.cuda.is_available():
        return False, "torch sees no GPU (torch.cuda.is_available() is False)"
    device = torch.device("cuda" if device is None else device)
    if device.type != "cuda":
        return False, f"the device is {device}, not a GPU"
    index = torch.cuda.current_device() if device.index is None else device.index
    if index >= torch.cuda.device_count():
        return False, f"torch sees no GPU {index}"
    return _probe(index)


@functools.cache
def _probe(index: int) -> tuple[bool, str]:
    """The answer for one GPU. Specs are looked up without any import."""
    arch = getattr(torch.cuda.get_device_properties(index), "gcnArchName", "").split(":")[0]
    if arch != ARCH:
        found = arch or "not an AMD GPU under ROCm"
        return False, f"GPU {index} is {torch.cuda.get_device_name(index)} ({found}); the kernel is written for {ARCH}"
    if importlib.util.find_spec("flydsl") is None:
        return False, "the flydsl package is not installed"
    spec = importlib.util.find_spec("kernels")
    roots = list(spec.submodule_search_locations or ()) if spec is not None else []
    if not any(all(os.path.exists(os.path.join(root, *f)) for f in FLYDSL_FILES) for root in roots):
        return False, ("FlyDSL's `kernels` package is not importable: "
                       "put the root of a FlyDSL source checkout on PYTHONPATH")  # fmt: skip
    return True, ""


def kernel_op(
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    top_k: int,
    *,
    weights: tuple[Tensor, Tensor, Tensor] | None = None,
    packed: tuple[Tensor, Tensor, Tensor, Tensor] | None = None,
    fast: bool = False,
    check: bool | str = True,
    share_n: int = 1,
    alloc: Callable[[int], Tensor] | None = None,
    config: dict | None = None,
):
    """Build the kernel's op (`zmoe.kernel.op.ZMoeOp`) for one set of weights on the GPU.

    Give either `weights` = (gate, up, down) in bf16 or `packed` = (w1, s1, w2, s2) in MXFP4. The
    op compiles a kernel when a call first needs it and keeps it.

    The guard (`zmoe.kernel.checks.guard`) is installed first. It reads the final instruction
    listing of every build before the build is launched and raises RuntimeError when the
    miscompile detector (LLVM issue llvm/llvm-project#225054) or the static LDS check flags it.
    That costs one more compile per build and process. The extra compile took 6 s and 11 s for
    the 16-row builds of a small layer with bf16 and with MXFP4 weights. For the 128-row MXFP4
    build of DeepSeek-V3's shape it took 48 to 58 s. These times were measured on system B on
    day 9. ZMOE_SKIP_CHECKS=1 in the environment switches the guard off.
    """
    from zmoe.kernel.checks import guard

    guard.install()
    from zmoe.kernel.op import ZMoeOp

    named = dict(config or {})
    if fast:
        named["fast"] = True
    if share_n != 1:
        named["share_n"] = share_n
    if packed is not None:
        return ZMoeOp(hidden_size, intermediate_size, num_experts, top_k, w_dtype="fp4",
                      packed=tuple(packed), check=check, alloc=alloc, **named)  # fmt: skip
    gate, up, down = weights
    return ZMoeOp(hidden_size, intermediate_size, num_experts, top_k, w_dtype="bf16",
                  Wg=gate, Wu=up, W2=down, check=check, alloc=alloc, **named)  # fmt: skip
