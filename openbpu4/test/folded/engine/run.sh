#!/usr/bin/env bash
set -euo pipefail
case ${1:-all} in
    bank|select|fetch|engine|service|all) ;;
    *) echo "usage: $0 [bank|select|fetch|engine|service|all]" >&2; exit 2 ;;
esac
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../../.."
out=${OB4_BUILD:-"$PWD/build/openbpu4"}
mkdir -p "$out"
export OB4_BUILD=$(cd "$out" && pwd)
rtl=openbpu4/rtl/folded
bank="$rtl/openbpu4_cim_topk_bank.sv"
selector=("$bank" "$rtl/openbpu4_fold_select.sv")
common=(--cc --exe --build --assert --output-split 18000 --output-split-cfuncs 300
        --build-jobs "${JOBS:-4}" -CFLAGS "-std=c++17 -ffp-contract=off")
if [[ ${1:-all} == bank || ${1:-all} == all ]]; then
    verilator "${common[@]}" --top-module openbpu4_cim_topk_bank --Mdir "$OB4_BUILD/topk-bank" \
        "$bank" "$here/bank.cpp"
    "$OB4_BUILD/topk-bank/Vopenbpu4_cim_topk_bank"
fi
if [[ ${1:-all} == select || ${1:-all} == all ]]; then
    verilator --lint-only -Wall --assert "${selector[@]}"
    verilator "${common[@]}" --top-module openbpu4_fold_select --Mdir "$OB4_BUILD/select" \
        "${selector[@]}" "$here/select.cpp"
    "$OB4_BUILD/select/Vopenbpu4_fold_select"
fi
if [[ ${1:-all} == fetch || ${1:-all} == all ]]; then
    verilator "${common[@]}" --top-module openbpu4_fold_fetch --Mdir "$OB4_BUILD/fetch" \
        openbpu4/rtl/core/openbpu4_pkg.sv "$rtl/openbpu4_fold_fetch.sv" "$here/fetch.cpp"
    "$OB4_BUILD/fetch/Vopenbpu4_fold_fetch"
fi
if [[ ${1:-all} == engine || ${1:-all} == service || ${1:-all} == all ]]; then
    openbpu4/tools/prepare-fpu.sh --if-needed
    verilator "${common[@]}" -DOB4_FROZEN_C2 --top-module tb_fold_engine --Mdir "$OB4_BUILD/engine" \
        "$OB4_BUILD/VortexFPU.sv" openbpu4/rtl/core/openbpu4_pkg.sv \
        openbpu4/rtl/allegro/dot/blackwell_dot_{signed_reduce_tree,fp32_pack}.sv \
        "$rtl"/openbpu4_cim_{d32,k64}.sv "${selector[@]}" \
        "$rtl"/openbpu4_fold_{score,fetch,engine}.sv \
        "$here/tb_fold_engine.sv" "$here/engine.cpp"
    if [[ ${1:-all} == service ]]; then
        "$OB4_BUILD/engine/Vtb_fold_engine" --service
    else
        "$OB4_BUILD/engine/Vtb_fold_engine"
    fi
fi
