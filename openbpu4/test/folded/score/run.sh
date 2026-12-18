#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../../.."
export OB4_BUILD=${OB4_BUILD:-$PWD/build/openbpu4}
mkdir -p "$OB4_BUILD"
OB4_BUILD=$(cd "$OB4_BUILD" && pwd)
flags=(--cc --assert --build -j "${JOBS:-5}" -CFLAGS "-std=c++17 -ffp-contract=off")
if [[ ${1:-all} != folded ]]; then
    native="$OB4_BUILD/score-native"
    grep -E '^openbpu4/rtl/(allegro/|tensor/openbpu4_k32|core/(openbpu4_pkg|openbpu4_tensor_pkg|openbpu4_tc_dot_array)\.sv)' \
        openbpu4/rtl/files.f > "$OB4_BUILD/score-native.f"
    verilator "${flags[@]}" --top-module tb_native --Mdir "$native" \
        -f "$OB4_BUILD/score-native.f" openbpu4/rtl/folded/openbpu4_cim_{d32,k64}.sv \
        "$here/tb_native.sv" --exe "$here/native.cpp"
    "$native/Vtb_native"
fi
if [[ ${1:-all} != native ]]; then
    openbpu4/tools/prepare-fpu.sh --if-needed
    verilator "${flags[@]}" --top-module tb_score --Mdir "$OB4_BUILD/score-folded" \
        "$OB4_BUILD/VortexFPU.sv" openbpu4/rtl/core/openbpu4_pkg.sv \
        openbpu4/rtl/allegro/dot/blackwell_dot_{signed_reduce_tree,fp32_pack}.sv \
        openbpu4/rtl/folded/openbpu4_{cim_d32,cim_k64,fold_score}.sv \
        "$here/tb_score.sv" --exe "$here/score.cpp"
    "$OB4_BUILD/score-folded/Vtb_score"
fi
