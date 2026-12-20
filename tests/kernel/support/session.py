"""This module provides the lock that keeps one test session per GPU.

The tests assume a GPU of their own, because two default builds of the kernel in two processes on one GPU meet
flag-wait deadlines.  A session therefore takes a lock per (user, HIP_VISIBLE_DEVICES) for its whole run, and a
second session refuses to start while the first one holds it.  ZMOE_SHARED_OK=1 switches the lock off.  The lock
sees test sessions of this user on this machine and does not see other programs or other users.  It is a file in
the temporary directory, so two sessions that must not see each other's lock (two GPUs that both appear as
device 0) need two values of TMPDIR.
"""
import fcntl
import os
import sys
import tempfile
import time

import pytest

_GPU_LOCK = None


def gpu_lock_path():
    return os.path.join(tempfile.gettempdir(), f"zmoe-gpu-{os.getuid()}-{os.environ.get('HIP_VISIBLE_DEVICES', 'all') or 'all'}.lock")


def take_gpu_lock():
    """Take the lock of this session's GPU, or raise pytest.UsageError naming the holder."""
    global _GPU_LOCK
    if _GPU_LOCK is not None or os.environ.get("ZMOE_SHARED_OK") == "1":
        return
    f = open(gpu_lock_path(), "a+")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.seek(0)
        holder = f.read().strip() or "unknown"
        f.close()
        raise pytest.UsageError(
            f"Z-MoE tests need the GPU to themselves: another test session holds {gpu_lock_path()} ({holder}). "
            "Wait for it to end, or set ZMOE_SHARED_OK=1 to share the GPU on purpose."
        ) from None
    f.seek(0)
    f.truncate()
    f.write(f"pid {os.getpid()} since {time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime())} UTC: {' '.join(sys.argv)[:200]}")
    f.flush()
    _GPU_LOCK = f  # held until the process ends
