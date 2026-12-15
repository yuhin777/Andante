#!/usr/bin/env bash
set -euo pipefail
case ${1:-all} in
    select|engine|service|all) ;;
    *) echo "usage: $0 [select|engine|service|all]" >&2; exit 2 ;;
esac
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../.."
out=${OB4_BUILD:-"$PWD/build/openbpu4-folded"}
mkdir -p "$out"
export OB4_BUILD=$(cd "$out" && pwd)
rtl=rtl/openbpu4/folded
common=(--cc --exe --build --assert --output-split 18000 --output-split-cfuncs 300
        --build-jobs "${JOBS:-4}" -CFLAGS "-std=c++17 -ffp-contract=off")
if [[ ${1:-all} == select || ${1:-all} == all ]]; then
    verilator --lint-only -Wall --assert "$rtl/openbpu4_fold_select.sv"
    verilator "${common[@]}" --top-module openbpu4_fold_select --Mdir "$OB4_BUILD/select" \
        "$rtl/openbpu4_fold_select.sv" "$here/select.cpp"
    "$OB4_BUILD/select/Vopenbpu4_fold_select"
fi
if [[ ${1:-all} != select ]]; then
    integration/openbpu4/baseline/prepare-fpu.sh --if-needed
    verilator "${common[@]}" --top-module tb_fold_engine --Mdir "$OB4_BUILD/engine" \
        "$OB4_BUILD/VortexFPU.sv" rtl/openbpu4/baseline/openbpu4_pkg.sv \
        "$rtl"/openbpu4_fold_{score,select,fetch,engine}.sv \
        "$here/tb_fold_engine.sv" "$here/engine.cpp"
    if [[ ${1:-all} == service ]]; then
        "$OB4_BUILD/engine/Vtb_fold_engine" --service
    else
        "$OB4_BUILD/engine/Vtb_fold_engine"
    fi
fi
