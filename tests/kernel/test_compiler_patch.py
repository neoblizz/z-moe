"""The lit test of the compiler patch (compiler_patches/inline-spiller-partial-sibling-spill.patch).

It needs the LLVM tools only (llc, FileCheck), no FlyDSL and no GPU:

    ZMOE_LLVM_BIN=<directory with llc and FileCheck> python -m pytest tests/kernel/test_compiler_patch.py

With an unpatched LLVM the test fails, which is the defect (llvm/llvm-project#225054), and with the patch it
passes.  Without ZMOE_LLVM_BIN it is skipped.
"""

import os
import subprocess

import pytest
from zmoe.kernel.checks import lanecheck

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))

BIN = os.environ.get("ZMOE_LLVM_BIN", "")
pytestmark = pytest.mark.skipif(not (BIN and os.path.exists(os.path.join(BIN, "llc"))), reason="ZMOE_LLVM_BIN is not set: it names the directory of the LLVM tools to test")


def test_lit(tmp_path):
    """The lit test the patch carries (compiler_patches/tests; the small reproducer of LLVM issue 225054, where the
    spill of a sibling that holds only sub3 was hoisted onto a loop-carried buffer resource), run as its RUN line says."""
    src = os.path.join(ROOT, "compiler_patches", "tests", "inline-spiller-partial-sibling-spill.ll")
    run = next(l for l in open(src) if l.startswith("; RUN:"))[len("; RUN:"):].strip()
    cmd = run.replace("%s", src).replace("llc ", os.path.join(BIN, "llc") + " ", 1).replace("| FileCheck", "| " + os.path.join(BIN, "FileCheck"))
    r = subprocess.run(["bash", "-o", "pipefail", "-c", cmd], capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, r.stderr[-1500:]
    out = str(tmp_path / "t.mir")
    subprocess.run(["bash", "-c", cmd.split("|")[0].replace("-o -", "-o " + out)], capture_output=True, text=True, timeout=600)
    rep = lanecheck.analyse(out)[3]
    assert not [r for r in rep if r[0] == "VIOLATION"]
