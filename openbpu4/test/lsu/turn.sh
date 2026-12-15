#!/usr/bin/env bash
# Use RTL_ROOT to run this bench against an archived checkout with unchanged sources.
# Only for the historical C5 diagnostic, set EXPECT_STARVATION=1.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "${RTL_ROOT:-$here/../../..}"
# This fixture can also replay a read-only tagged source snapshot.
rtl=openbpu4/rtl
core=$rtl/core
prepare=openbpu4/tools/prepare-fpu.sh
if [[ -n ${RTL_ROOT:-} && -d rtl/openbpu4/baseline ]]; then
    rtl=rtl
    core=$rtl/openbpu4/baseline
    prepare=integration/openbpu4/baseline/prepare-fpu.sh
fi
profile=${1:-attention}
flags=()
case $profile in
    attention) flags+=("-GATTENTION_ONLY=1'b1") ;;
    generic) flags+=("-GATTENTION_ONLY=1'b0") ;;
    t4) flags+=(-DTURN_T4 "-GATTENTION_ONLY=1'b0") ;;
    *) echo 'usage: turn.sh [attention|generic|t4]' >&2; exit 2 ;;
esac
export OB4_BUILD=${OB4_BUILD:-"$PWD/build/openbpu4-v2"}
out="$OB4_BUILD/lsu/turn-$profile"
mkdir -p "$out"
if [[ -z ${VORTEX_FPU:-} ]]; then
    "$prepare" --if-needed
    VORTEX_FPU="$OB4_BUILD/VortexFPU.sv"
fi
args=()
if [[ ${EXPECT_STARVATION:-0} == 1 ]]; then
    args+=(+expect-starvation)
elif [[ $profile != t4 ]]; then
    flags+=(-DTURN_WAIT)
fi
verilator --binary --timing --assert --output-split 18000 --output-split-cfuncs 300 \
    --build-jobs "${JOBS:-2}" --Mdir "$out" --top-module tb_lsu_turn "${flags[@]}" \
    "$VORTEX_FPU" "$rtl/allegro/common/blackwell_banked_sram.sv" \
    "$core"/openbpu4_{pkg,divider,int_lane,lsu_decode,lsu_port,wb_arbiter,simt_fpu,simt_core,smem_fabric}.sv \
    "$here/tb_lsu_turn.sv"
"$out/Vtb_lsu_turn" +verilator+seed+1 "${args[@]}"
