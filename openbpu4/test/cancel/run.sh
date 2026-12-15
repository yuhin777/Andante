#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../.."
out=${OB4_BUILD:-"$PWD/build/openbpu4-v2"}/cancel
mkdir -p "$out"
verilator --binary --timing --assert --build-jobs "${JOBS:-1}" --Mdir "$out" \
    --top-module tb_v2_cancel \
    openbpu4/rtl/allegro/common/blackwell_{fifo,banked_sram}.sv \
    openbpu4/rtl/core/openbpu4_{pkg,tma_engine,smem_fabric}.sv \
    openbpu4/rtl/folded/openbpu4_fold_ctrl.sv \
    openbpu4/rtl/tensor/openbpu4_direct_fetch.sv "$here/tb_v2_cancel.sv"
"$out/Vtb_v2_cancel"
