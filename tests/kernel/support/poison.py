"""Fill fresh GPU tensors with a pattern.

A byte that a launch reads before anything wrote it then gives a wrong or changing result every time, where an
unfilled buffer would give it now and then.  conftest.py installs a pattern for a whole session when ZMOE_POISON
is set, and test_poison_and_ties.py uses the context manager.
"""
import contextlib

import torch

PATTERNS = ("ff", "nan", "one", "rand")  # 0xFF bytes; bf16 NaN words (0x7FC0); int32 words of 1 (first flag epoch / plan stamp); random bytes
_empty = torch.empty


def poison_(t, how):
    """Fill the bytes of a contiguous GPU tensor in place; returns it."""
    assert how in PATTERNS, how
    if t.is_cuda and t.numel() and t.is_contiguous():
        b = t.view(-1).view(torch.uint8)
        n = b.numel()
        if how == "ff":
            b.fill_(255)
        elif how == "rand":
            b.random_(0, 256)
        else:
            pat = torch.tensor([0xC0, 0x7F, 0xC0, 0x7F] if how == "nan" else [1, 0, 0, 0], dtype=torch.uint8, device=t.device)
            b.copy_(pat.repeat(n // 4 + 1)[:n])
    return t


def install(how):
    """From now on every tensor torch.empty hands out on the GPU is poisoned."""
    torch.empty = lambda *a, **kw: poison_(_empty(*a, **kw), how)


def uninstall():
    torch.empty = _empty


@contextlib.contextmanager
def poisoned(how):
    prev = torch.empty
    install(how)
    try:
        yield
    finally:
        torch.empty = prev
