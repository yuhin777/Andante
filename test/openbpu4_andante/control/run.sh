#!/usr/bin/env bash
set -euo pipefail
case ${1:-all} in
  ctrl|l2|all) ;;
  *) echo "usage: $0 [ctrl|l2|all]" >&2; exit 2 ;;
esac
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../.."
out=${OB4_BUILD:-"$PWD/build/openbpu4-folded"}
mkdir -p "$out"
out=$(cd "$out" && pwd)
base=rtl/openbpu4/baseline
common=(--assert --build-jobs "${JOBS:-2}" "$base/openbpu4_pkg.sv")
if [[ ${1:-all} != l2 ]]; then
    for config in 10 20 21; do
        cores=${config:0:1}
        hart=${config:1:1}
        dir="$out/ctrl-$config"
        verilator --cc --exe --build "${common[@]}" --Mdir "$dir" \
            --top-module openbpu4_fold_ctrl -GNUM_CORES="$cores" -GHART_ID="$hart" \
            -CFLAGS "-std=c++17 -DTEST_CORES=$cores -DTEST_HART=$hart" \
            rtl/openbpu4/folded/openbpu4_fold_ctrl.sv "$here/ctrl.cpp"
        "$dir/Vopenbpu4_fold_ctrl"
    done
fi
if [[ ${1:-all} != ctrl ]]; then
    verilator --binary --timing "${common[@]}" --Mdir "$out/fold-l2" \
        --top-module tb_fold_l2 "$base/openbpu4_l1d_cache.sv" \
        "$base/openbpu4_l2_cache.sv" "$here/tb_fold_l2.sv"
    "$out/fold-l2/Vtb_fold_l2"
fi
