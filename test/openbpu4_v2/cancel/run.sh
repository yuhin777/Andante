#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../.."
out=${OB4_BUILD:-"$PWD/build/openbpu4-v2"}/cancel
mkdir -p "$out"
verilator --binary --timing --assert --build-jobs "${JOBS:-1}" --Mdir "$out" \
    --top-module tb_v2_cancel \
    rtl/allegro/common/blackwell_{fifo,banked_sram}.sv \
    rtl/openbpu4/baseline/openbpu4_{pkg,tma_engine,smem_fabric}.sv \
    rtl/openbpu4/folded/openbpu4_fold_ctrl.sv \
    rtl/openbpu4/v2/openbpu4_direct_fetch.sv "$here/tb_v2_cancel.sv"
"$out/Vtb_v2_cancel"
