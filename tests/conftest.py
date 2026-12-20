"""This file sets up the two tiers of tests.

The CPU tier runs on any machine with torch and is selected with `pytest -m "not gpu"`. Tests
marked `gpu` launch the kernel, and they are skipped, with the reason, where
`zmoe.kernel_available()` says that the kernel cannot run. A run that skipped them says so in one
line at its end, also with `-q`, because a device run in which torch saw no GPU would otherwise
end green without having launched anything.
"""

import pytest
import torch

import zmoe
from zmoe import workloads

NO_KERNEL = "the kernel cannot run here"


def pytest_addoption(parser):
    # The kernel's own suite (tests/kernel) has two kinds of tests that stay off by default; its README says why.
    parser.addoption("--controls", action="store_true", default=False,
                     help="run the kernel tests marked controls (tests/kernel/README.md)")
    parser.addoption("--two-process", action="store_true", default=False,
                     help="run the kernel tests marked two_process (tests/kernel/README.md)")


def pytest_configure(config):
    config.addinivalue_line("markers", "gpu: launches the kernel; needs an MI355X and FlyDSL")
    torch.set_num_threads(1)  # the tensors of the CPU tier are small: a thread pool only costs, most on a busy machine


def pytest_collection_modifyitems(config, items):
    available, why = zmoe.kernel_available()
    if available:
        return
    skip = pytest.mark.skip(reason=f"{NO_KERNEL}: {why}")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip)


def pytest_terminal_summary(terminalreporter):
    reasons = [r.longrepr[2] for r in terminalreporter.stats.get("skipped", []) if isinstance(r.longrepr, tuple)]
    ours = [reason for reason in reasons if NO_KERNEL in reason]
    if ours:
        why = ours[0].removeprefix("Skipped: ")
        terminalreporter.write_line(f"zmoe: {len(ours)} tests or test files of the kernel were skipped, because {why}")


@pytest.fixture(scope="session")
def toy():
    """bf16 weights of the toy shape (E 16, K 4, H 256, I 256) on the CPU."""
    return workloads.make_weights("toy", "bf16", seed=0, device="cpu")


@pytest.fixture(scope="session")
def toy_mxfp4():
    """MXFP4 weights of the toy shape on the CPU."""
    return workloads.make_weights("toy", "mxfp4", seed=0, device="cpu")
