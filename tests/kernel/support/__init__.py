"""Helpers of the kernel's tests.

    inputs.py          the workloads of zmoe.workloads under the names of the kernel's arguments
    lockchk.py         the lock plan on the device against its host mirror, word for word
    float_planner.py   a float planner for lock-step row pieces, an independent reference of the integer rule
    isa_dump.py        compiles the DeepSeek-V3 kernel without a launch, for tests that read its ISA
    lds_race.py        a reproducer, without Z-MoE, of an LDS read that an asynchronous load overtakes; racy on
                       purpose, started only by a test marked controls
    pair.sh, share.py  two processes on one GPU, started together; used by the tests marked two_process
    poison.py          fills fresh GPU tensors with a pattern
    session.py         one test session per GPU
"""
