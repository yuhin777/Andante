#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../.."
out=${OB4_BUILD:-"$PWD/build/openbpu4-direct"}
mkdir -p "$out"
verilator --cc --assert --build -j "${JOBS:-4}" -CFLAGS "-std=c++17 -ffp-contract=off" \
    --top-module tb_direct --Mdir "$out/obj" rtl/openbpu4/baseline/openbpu4_pkg.sv \
    rtl/openbpu4/v2/openbpu4_direct_fetch.sv "$here/tb_direct.sv" --exe "$here/direct.cpp"
"$out/obj/Vtb_direct"
