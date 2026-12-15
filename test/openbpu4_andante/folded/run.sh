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
    top=(--assert --top-module openbpu4_xrt --Mdir "$OB4_BUILD" "$param" "${sources[@]}")
    verilator --lint-only "${top[@]}"
    if [[ $(verilator --help 2>/dev/null) == *--json-only* ]]; then
        tree="$OB4_BUILD/xrt-$cfg.json"
        verilator --json-only --json-only-output "$tree" --json-only-meta-output "$tree.meta" "${top[@]}"
    else
        tree="$OB4_BUILD/xrt-$cfg.xml"
        verilator --xml-only --xml-output "$tree" "${top[@]}"
    fi
    python3 -B test/openbpu4_baseline/check_pe.py "$tree" 2
    python3 -B "$here/hierarchy.py" "$tree" "$cfg"
done
if [[ ${1:-} == hierarchy ]]; then exit 0; fi
param="-GENABLE_FOLD=1'b1"
verilator --binary --timing --assert --top-module tb_router_parallel --build-jobs "${JOBS:-4}" \
    --Mdir "$OB4_BUILD/router" "$param" "${sources[@]}" test/openbpu4_baseline/tb_router_parallel.sv
"$OB4_BUILD/router/Vtb_router_parallel"
verilator --binary --timing --assert --top-module tb_u250 --build-jobs "${JOBS:-4}" \
    --output-split 18000 --output-split-cfuncs 300 --Mdir "$OB4_BUILD/folded-u250" \
    "$param" "${sources[@]}" test/openbpu4_baseline/tb_u250.sv
"$OB4_BUILD/folded-u250/Vtb_u250"
