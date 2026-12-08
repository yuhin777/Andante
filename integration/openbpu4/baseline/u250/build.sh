#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../../.."
export OB4_BUILD=${OB4_BUILD:-"$PWD/build/openbpu4-baseline"}
"$here/../generate-fpu.sh"
OB4_BUILD=$(cd "$OB4_BUILD" && pwd)
out="$OB4_BUILD/u250_ip"
mkdir -p "$out"
vivado -mode batch -source "$here/package.tcl" -log "$out/vivado.log" -journal "$out/vivado.jou"
cd "$out"
v++ --link --target hw --platform xilinx_u250_gen3x16_xdma_4_1_202210_1 \
    --connectivity.nk openbpu4_xrt:1:openbpu4_xrt_1 \
    --connectivity.sp 'openbpu4_xrt_1.m_axi_gmem:DDR[0]' \
    --clock.freqHz 50000000:openbpu4_xrt_1.ap_clk \
    --vivado.prop "run.impl_1.STEPS.PLACE_DESIGN.TCL.PRE=$here/place.tcl" \
    -o openbpu4.xclbin openbpu4_xrt.xo
