#!/usr/bin/env bash
# First produce a golden RTL transcript, then compare the standalone
# Vivado functional netlist against it under deterministic port stalls.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
mode=${1:?usage: binding.sh rtl NEW_DIR | binding.sh mapped NEW_DIR ENGINE_DIR RTL_TRACE}
mkdir "${2:?missing destination}"
out=$(cd "$2" && pwd)
cd "$src/../../.."
if [[ $mode == rtl ]]; then
    export OB4_BUILD=$out
    integration/openbpu4/baseline/prepare-fpu.sh --if-needed
    verilator --binary --assert --timing --timescale 1ns/1ps --top-module engine_binding \
        -j "${JOBS:-2}" --Mdir "$out/obj" "$out/VortexFPU.sv" \
        -f rtl/openbpu4/baseline/files.f "$src/engine_binding.sv"
    (cd "$out" && obj/Vengine_binding | tee sim.log)
elif [[ $mode == mapped ]]; then
    engine=$(realpath "${3:?missing standalone implementation}")
    golden=$(realpath "${4:?missing RTL transcript}")
    cd "$out"
    xvlog "$engine/engine_funcsim.v" "$XILINX_VIVADO/data/verilog/src/glbl.v"
    xvlog -sv "$src/engine_binding.sv"
    xelab engine_binding glbl -L unisims_ver -L unimacro_ver -L secureip -s mapped
    xsim mapped -runall | tee sim.log
    cmp "$golden" engine.trace
else
    exit 2
fi
grep -q 'PASS engine binding' "$out/sim.log"
sha256sum "$out/engine.trace"
