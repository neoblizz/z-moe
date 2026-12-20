#!/bin/bash
# pmc.sh <out dir> <counter,counter,...> -- <driver command...>
#
# One rocprofv3 run with hardware counters around a driver: every kernel dispatch of the driver gets its own
# counter values. The counters of interest sit at the L2 cache (TCC) of each XCD; `rocprofv3 -L` lists them.
#
#   benchmarks/bytes/pmc.sh out/cal_r TCC_EA0_RDREQ_sum,TCC_EA0_RDREQ_32B_sum,TCC_EA0_RDREQ_64B_sum,TCC_EA0_RDREQ_128B_sum -- \
#       python benchmarks/bytes/cal.py
#
# At most 4 counters in one run: the L2 has four counter slots per instance. More would need a second pass over the
# driver. FlyDSL's profiling guide warns of a GPU hang with collection in several passes on another device
# (gfx942); we kept every run to one pass and did not try more. The builds are the ones every timing ran: no FlyDSL
# debug info. The system ROCm libraries are preloaded by bare name, because the torch wheel brings its own copies
# and rocprofv3 aborts when both are loaded (trace/capture.sh has the details).
#
# Needs rocprofv3 of ROCm 7.2.0 and one MI355X. PMC_GPU picks the GPU (default 0), PMC_TIMEOUT the time limit in
# seconds (default 900), ROCM_LIB the directory of the system ROCm libraries (default /opt/rocm/lib).
# Output: <out>/out_counter_collection.csv and <out>/out_kernel_trace.csv from rocprofv3, <out>/run.log from the driver.
set -uo pipefail
OUT=$1; CTR=$2; shift 2; [ "${1:-}" = "--" ] && shift
N=$(echo "$CTR" | tr ',' '\n' | grep -c .)
[ "$N" -ge 1 ] && [ "$N" -le 4 ] || { echo "pmc.sh: $N counters: refused (1 to 4 in one run)"; exit 2; }
export ROCR_VISIBLE_DEVICES=${PMC_GPU:-0} HIP_VISIBLE_DEVICES=0
ROCM_LIB=${ROCM_LIB:-/opt/rocm/lib}
export LD_LIBRARY_PATH=$ROCM_LIB:${LD_LIBRARY_PATH:-}
export LD_PRELOAD=libamdhip64.so:libhsa-runtime64.so:librocprofiler-register.so:librocprofiler-sdk.so:libhsa-amd-aqlprofile64.so${LD_PRELOAD:+:$LD_PRELOAD}
rm -rf "$OUT"; mkdir -p "$OUT"
echo "+ rocprofv3 -d $OUT -o out -f csv --kernel-trace --truncate-kernels --pmc $(echo $CTR | tr ',' ' ') -- $*" > "$OUT/pmc.cmd"
T0=$(date +%s.%N)
# shellcheck disable=SC2046
timeout -k 20 ${PMC_TIMEOUT:-900} rocprofv3 -d "$OUT" -o out -f csv --kernel-trace --truncate-kernels --pmc $(echo $CTR | tr ',' ' ') -- "$@" > "$OUT/run.log" 2>&1
RC=$?
T1=$(date +%s.%N)
CSV=$(find "$OUT" -name '*counter_collection.csv' | head -1)
echo "PMC $OUT [$CTR] exit=$RC wall=$(echo "$T1 - $T0" | bc) s rows=$([ -n "$CSV" ] && wc -l < "$CSV" || echo 0) csv=${CSV:-none}"
grep -n -i -E "hang|hw exception|fatal|error|not supported|invalid|abort|Traceback" "$OUT/run.log" | head -8
exit $RC
