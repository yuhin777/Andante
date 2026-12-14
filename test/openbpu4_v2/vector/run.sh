#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../.."
export OB4_BUILD=${OB4_BUILD:-$PWD/build/openbpu4-v2-vector}
mkdir -p "$OB4_BUILD"
OB4_BUILD=$(cd "$OB4_BUILD" && pwd)
python3 -B "$here/oracle.py" "$OB4_BUILD/vector.txt"
integration/openbpu4/baseline/prepare-fpu.sh --if-needed
case ${FIXED_TMEM_ACK:-0} in
    0|1) mode=${FIXED_TMEM_ACK:-0} ;;
    *) echo "FIXED_TMEM_ACK must be 0 or 1" >&2; exit 2 ;;
esac
verilator "-GFIXED_TMEM_ACK=1'b$mode" --cc --assert --build -j "${JOBS:-4}" -CFLAGS "-std=c++17" \
    --top-module tb_vec --Mdir "$OB4_BUILD/vector" "$OB4_BUILD/VortexFPU.sv" \
    rtl/openbpu4/baseline/openbpu4_{pkg,tensor_pkg}.sv \
    rtl/openbpu4/v2/openbpu4_vec{_lane,}.sv "$here/tb_vec.sv" --exe "$here/vector.cpp"
"$OB4_BUILD/vector/Vtb_vec" "$OB4_BUILD/vector.txt" "$@"
