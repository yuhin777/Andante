#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../.."
rtl=openbpu4/rtl
core=$rtl/core
profile=${1:-attention}
flags=()
case $profile in
    attention) flags+=("-GATTENTION_ONLY=1'b1") ;;
    generic) flags+=("-GATTENTION_ONLY=1'b0") ;;
    *) echo 'usage: turn.sh [attention|generic]' >&2; exit 2 ;;
esac
export OB4_BUILD=${OB4_BUILD:-"$PWD/build/openbpu4"}
out="$OB4_BUILD/lsu/turn-$profile"
mkdir -p "$out"
if [[ -z ${VORTEX_FPU:-} ]]; then
    openbpu4/tools/prepare-fpu.sh --if-needed
    VORTEX_FPU="$OB4_BUILD/VortexFPU.sv"
fi
verilator --binary --timing --assert --output-split 18000 --output-split-cfuncs 300 \
    --build-jobs "${JOBS:-2}" --Mdir "$out" --top-module tb_lsu_turn "${flags[@]}" \
    "$VORTEX_FPU" "$rtl/allegro/common/blackwell_banked_sram.sv" \
    "$core"/openbpu4_{pkg,divider,int_lane,lsu_decode,lsu_port,wb_arbiter,simt_fpu,simt_core,smem_fabric}.sv \
    "$here/tb_lsu_turn.sv"
"$out/Vtb_lsu_turn" +verilator+seed+1
