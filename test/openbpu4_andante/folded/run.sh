#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../.."
export OB4_BUILD=${OB4_BUILD:-"$PWD/build/openbpu4-folded"}
mkdir -p "$OB4_BUILD"
OB4_BUILD=$(cd "$OB4_BUILD" && pwd)
integration/openbpu4/baseline/prepare-fpu.sh --if-needed
sources=("$OB4_BUILD/VortexFPU.sv" -f rtl/openbpu4/baseline/files.f)
for cfg in 0 1; do
    param="-GENABLE_FOLD=1'b$cfg"
    xml="$OB4_BUILD/xrt-$cfg.xml"
    verilator --lint-only --assert --top-module openbpu4_xrt "$param" "${sources[@]}"
    verilator --xml-only --assert --xml-output "$xml" --top-module openbpu4_xrt \
        "$param" "${sources[@]}"
    python3 test/openbpu4_baseline/check_pe.py "$xml" 2
    python3 "$here/hierarchy.py" "$xml" "$cfg"
done
param="-GENABLE_FOLD=1'b1"
verilator --binary --timing --assert --top-module tb_router_parallel --build-jobs "${JOBS:-4}" \
    --Mdir "$OB4_BUILD/router" "$param" "${sources[@]}" test/openbpu4_baseline/tb_router_parallel.sv
"$OB4_BUILD/router/Vtb_router_parallel"
verilator --binary --timing --assert --top-module tb_u250 --build-jobs "${JOBS:-4}" \
    --output-split 18000 --output-split-cfuncs 300 --Mdir "$OB4_BUILD/folded-u250" \
    "$param" "${sources[@]}" test/openbpu4_baseline/tb_u250.sv
"$OB4_BUILD/folded-u250/Vtb_u250"
