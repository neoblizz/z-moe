#!/bin/bash
# capture.sh: one rocprofv3 run around a driver command, for MI355X with ROCm 7.2.0.
#
#   benchmarks/trace/capture.sh [options] -- <driver command...>
#
#   -m MODE      att (default: a thread trace) | discover (kernel names and timings, no trace) | ktrace (kernel trace only)
#   -r REGEX     kernel include regex, searched in the kernel name               [.*]
#   -c CU        --att-target-cu: the compute unit traced in each shader engine  [1]
#   -e MASK      --att-shader-engine-mask (one bit per shader engine; an MI355X has 32, 4 per XCD)  [0xF]
#   -s MASK      --att-simd-select (bit mask of SIMDs)                           [0xF]
#   -b BYTES     --att-buffer-size                                               [0x10000000]
#   -i RANGE     --kernel-iteration-range, e.g. "[4-4]"                          [unset: the first dispatch]
#   -a N         --att-activity N (0 = off)                                      [0]
#   -o DIR       output directory; it is emptied first                           [out/att]
#   -g GPU       GPU index (ROCR_VISIBLE_DEVICES)                                [$HIP_VISIBLE_DEVICES or 0]
#   -l DIR       directory of librocprof-trace-decoder.so                        [$ATT_LIB]
#   -n           no FlyDSL debug info (default: FLYDSL_DEBUG_ENABLE_DEBUG_INFO=1, which maps instructions to source lines)
#   -x "ARGS"    more rocprofv3 arguments
#
# What it needs: rocprofv3 of ROCm 7.2.0 and, for mode att, the trace decoder (rocprof-trace-decoder 0.1.6). The
# decoder is not part of ROCm 7.2.0: download it from its upstream release and pass its lib directory with -l.
# A capture of one launch takes 1 to 3 minutes and writes up to a few GB. The traced launch is not a timing.
#
# Example: trace compute unit 4 of four shader engines during launch 9 of the kernel `zmoe`, at the 4,096-token
# balanced point (the driver of the byte counts makes the calls; -e 0xFFFFFFFF traces all 32 shader engines):
#   benchmarks/trace/capture.sh -r '^zmoe$' -c 4 -e 0xF -i 9 -b 0x7FFFFFFF -l $DECODER/lib -o out/att -- \
#       python benchmarks/bytes/drv.py --runs default@showcase --calls 12
#
# Notes
#  * The GPU is chosen with ROCR_VISIBLE_DEVICES, because rocprofv3 works below HIP. HIP then sees one device,
#    so HIP_VISIBLE_DEVICES is set to 0.
#  * The torch wheel brings its own copies of the HIP runtime and of the profiler's registration library, and
#    rocprofv3's tool library links the system copies. With both loaded the tool aborts ("api registration failed
#    with error code 16"). Preloading the system libraries by bare name makes torch resolve to them.
#  * At the end it prints the ui_output_agent_*_dispatch_* directories and every line of the log that hints at a
#    damaged trace. An export holds the source paths of the machine it was made on.
set -uo pipefail
MODE=att; REGEX='.*'; CU=1; SE=0xF; SIMD=0xF; BUF=0x10000000; ITER=""; ACT=0; OUT=out/att
GPU=${HIP_VISIBLE_DEVICES:-0}; DBG=1; EXTRA=""; ATT_LIB=${ATT_LIB:-}
while getopts "m:r:c:e:s:b:i:a:o:g:l:nx:" o; do
  case $o in
    m) MODE=$OPTARG;; r) REGEX=$OPTARG;; c) CU=$OPTARG;; e) SE=$OPTARG;; s) SIMD=$OPTARG;; b) BUF=$OPTARG;;
    i) ITER=$OPTARG;; a) ACT=$OPTARG;; o) OUT=$OPTARG;; g) GPU=$OPTARG;; l) ATT_LIB=$OPTARG;; n) DBG=0;; x) EXTRA=$OPTARG;;
    *) sed -n 2,26p "$0"; exit 2;;
  esac
done
shift $((OPTIND-1)); [ "${1:-}" = "--" ] && shift
[ $# -gt 0 ] || { echo "capture.sh: no driver command"; exit 2; }
if [ "$MODE" = att ] && [ ! -e "$ATT_LIB/librocprof-trace-decoder.so" ]; then
  echo "capture.sh: mode att needs the trace decoder: pass the directory of librocprof-trace-decoder.so with -l or in ATT_LIB"; exit 2
fi

export ROCR_VISIBLE_DEVICES=$GPU HIP_VISIBLE_DEVICES=0
ROCM_LIB=${ROCM_LIB:-/opt/rocm/lib}
export LD_LIBRARY_PATH=$ROCM_LIB:${LD_LIBRARY_PATH:-}
export LD_PRELOAD=libamdhip64.so:libhsa-runtime64.so:librocprofiler-register.so:librocprofiler-sdk.so:libhsa-amd-aqlprofile64.so${LD_PRELOAD:+:$LD_PRELOAD}
[ "$DBG" = 1 ] && export FLYDSL_DEBUG_ENABLE_DEBUG_INFO=1
rm -rf "$OUT"; mkdir -p "$OUT"
ARGS=(-d "$OUT" -o out -f csv --kernel-trace --truncate-kernels)
case $MODE in
  discover) ARGS+=(--stats);;
  ktrace)   ARGS+=(--kernel-include-regex "$REGEX");;
  att)      ARGS+=(--att --att-library-path "$ATT_LIB" --att-target-cu "$CU" --att-shader-engine-mask "$SE"
                   --att-simd-select "$SIMD" --att-buffer-size "$BUF" --kernel-include-regex "$REGEX")
            [ -n "$ITER" ] && ARGS+=(--kernel-iteration-range "$ITER")
            [ "$ACT" != 0 ] && ARGS+=(--att-activity "$ACT");;
  *) echo "capture.sh: bad mode $MODE"; exit 2;;
esac
echo "+ rocprofv3 ${ARGS[*]} $EXTRA -- $*" > "$OUT/capture.cmd"
T0=$(date +%s.%N)
# shellcheck disable=SC2086
rocprofv3 "${ARGS[@]}" $EXTRA -- "$@" > "$OUT/capture.log" 2>&1
RC=$?
T1=$(date +%s.%N)
echo "rocprofv3 exit=$RC wall=$(echo "$T1 - $T0" | bc) s  log=$OUT/capture.log"
echo "--- lines of the log that hint at a damaged trace (none is good):"
grep -n -i -E "data lost|buffer full|incomplete|context save|INVALID_SHADER|not found|not supported|error|fatal" "$OUT/capture.log" | head -20
if [ "$MODE" = att ]; then
  echo "--- exports:"
  for d in $(find "$OUT" -maxdepth 3 -type d -name 'ui_output_agent_*' | sort); do
    echo "$d wavefronts=$(ls "$d" | grep -c -E '^se[0-9]+_sm') files=$(ls "$d" | wc -l) size=$(du -sh "$d" | cut -f1)"
  done
fi
find "$OUT" -maxdepth 3 -name '*kernel_stats.csv' -exec sh -c 'echo "--- $1"; head -20 "$1"' _ {} \;
exit $RC
