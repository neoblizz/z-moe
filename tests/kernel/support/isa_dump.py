"""Compile the DeepSeek-V3 kernel without a launch, so that a test can read its LLVM IR and final ISA.

    FLYDSL_DUMP_IR=1 FLYDSL_DUMP_DIR=<dir> FLYDSL_RUNTIME_ENABLE_CACHE=0 python isa_dump.py <BM> [ktime 0|1] [bf16|fp4]
"""
import sys

from zmoe.kernel.zmoe import ZMoeConfig, compile_only

cfg = ZMoeConfig(H=7168, I=2048, E=256, K=8, BM=int(sys.argv[1]), ktime=len(sys.argv) > 2 and sys.argv[2] == "1",
                 w_dtype=sys.argv[3] if len(sys.argv) > 3 else "bf16")
print("lds_bytes", cfg.lds_bytes, "g_slots", [cfg.g_slots(n) for n in range(1, cfg.nm + 1)], "nbd", [cfg.nbd(n) for n in range(1, cfg.nm + 1)])
compile_only(cfg)
