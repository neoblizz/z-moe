"""These tests check that the examples print what
their docstrings say."""

import ast
import os
import re
import subprocess
import sys
from pathlib import Path

import zmoe

ROOT = Path(__file__).resolve().parent.parent


def run(name):
    """(stdout lines of the example, the indented lines of its docstring that follow `Expected output`)."""
    path = ROOT / "examples" / name
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT), os.environ.get("PYTHONPATH", "")]), OMP_NUM_THREADS="1")
    done = subprocess.run([sys.executable, str(path)], capture_output=True, text=True, env=env, check=True)
    doc = ast.get_docstring(ast.parse(path.read_text()))
    expected = [line.strip() for line in doc.split("Expected output")[1].splitlines() if line.startswith("    ")]
    return done.stdout.splitlines(), expected


def test_01_hello():
    lines, expected = run("01_hello.py")
    assert len(lines) == len(expected) == 3
    if zmoe.kernel_available()[0]:
        expected[0] = "backend: kernel"
    assert lines == expected
    assert lines[-1] == "outside the tolerance of the loop: 0 of 2048 elements"


def test_02_from_torch():
    lines, expected = run("02_from_torch.py")
    if zmoe.kernel_available()[0]:
        expected[1] = expected[1].replace("backend reference", "backend kernel")
    assert lines[:2] == expected[:2]
    match = re.fullmatch(r"largest difference: (\d+\.\d) % of the output's rms", lines[2])
    assert match and re.fullmatch(r"largest difference: (\d+\.\d) % of the output's rms", expected[2])
    assert 0 < float(match.group(1)) < 6  # bf16 rounding of a sum of 512 terms, never an error of the formula
