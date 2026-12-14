#!/usr/bin/env bash
# Compile the same measurement fixture against either checkout.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "${1:?usage: run.sh CHECKOUT OUTPUT}" && pwd)
mkdir -p "${2:?missing output directory}"
export OB4_BUILD=$(cd "$2" && pwd)
settings=()
case ${FP_SLOTS:-default} in
    default) ;;
    2) settings=(-DBENCH_FP_TAG_BITS=1) ;;
    4) settings=(-DBENCH_FP_TAG_BITS=2) ;;
    8) settings=(-DBENCH_FP_TAG_BITS=3) ;;
    16) settings=(-DBENCH_FP_TAG_BITS=4) ;;
    *) echo "Expected FP_SLOTS in {2,4,8,16}" >&2; exit 2 ;;
esac
cd "$repo"
core=rtl/openbpu4/baseline/openbpu4_simt_core.sv
if grep -q 'fault_now_o' "$core"; then
    settings+=(-DBENCH_HAS_FAULT_NOW)
fi
if grep -q 'vec_owners' "$core"; then
    settings+=(-DBENCH_HAS_VEC)
fi
if grep -q 'cancel_i' "$core"; then
    settings+=(-DBENCH_HAS_CANCEL)
fi
case ${FP_SHARED:-0} in
    0) ;;
    1) settings+=(-DBENCH_SHARED_PES) ;;
    *) echo "Expected FP_SHARED in {0,1}" >&2; exit 2 ;;
esac
integration/openbpu4/baseline/prepare-fpu.sh
for idx in 0 1; do
    out=$OB4_BUILD/idx$idx
    mkdir -p "$out"
    verilator --binary --timing --assert --output-split 18000 --output-split-cfuncs 300 \
        --build-jobs "${JOBS:-5}" --top-module tb_simt_perf --Mdir "$out/obj" \
        "${settings[@]}" "-GENABLE_IDX=1'b$idx" "$OB4_BUILD/VortexFPU.sv" \
        -f rtl/openbpu4/baseline/files.f "$here/tb_simt_perf.sv"
    python3 "$here/measure.py" "$out"
done
cmp "$OB4_BUILD/idx0/metrics.csv" "$OB4_BUILD/idx1/metrics.csv"
