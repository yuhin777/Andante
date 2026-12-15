#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../.."
export OB4_BUILD=${OB4_BUILD:-$PWD/build/openbpu4-score}
mkdir -p "$OB4_BUILD"
OB4_BUILD=$(cd "$OB4_BUILD" && pwd)
flags=(--cc --assert --build -j "${JOBS:-5}" -CFLAGS "-std=c++17 -ffp-contract=off")
if [[ ${1:-all} != folded ]]; then
    native="$OB4_BUILD/native"
    grep -E '^rtl/(allegro/|openbpu4/v2/openbpu4_k32|openbpu4/baseline/(openbpu4_pkg|openbpu4_tensor_pkg|openbpu4_tc_dot_array)\.sv)' \
        rtl/openbpu4/baseline/files.f > "$OB4_BUILD/native.f"
    verilator "${flags[@]}" --top-module tb_native --Mdir "$native" \
        -f "$OB4_BUILD/native.f" "$here/tb_native.sv" --exe "$here/native.cpp"
    "$native/Vtb_native"
fi
if [[ ${1:-all} != native ]]; then
    integration/openbpu4/baseline/prepare-fpu.sh --if-needed
    verilator "${flags[@]}" --top-module tb_score --Mdir "$OB4_BUILD/folded" \
        "$OB4_BUILD/VortexFPU.sv" rtl/openbpu4/folded/openbpu4_fold_score.sv \
        "$here/tb_score.sv" --exe "$here/score.cpp"
    "$OB4_BUILD/folded/Vtb_score"
fi
