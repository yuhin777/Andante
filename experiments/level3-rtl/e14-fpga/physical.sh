#!/usr/bin/env bash
# Run one independent 50 MHz U250 implementation per new output directory.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
mode=${1:?usage: physical.sh native|engine|folded ooc|default|split NEW_DIRECTORY}
flow=${2:?missing flow}
[[ $mode == native || $mode == engine || $mode == folded ]]
[[ $flow == ooc || $flow == default || $flow == split ]]
[[ $mode != engine || $flow == ooc ]]
mkdir "${3:?missing output directory}"
out=$(cd "$3" && pwd)
exec > >(tee "$out/run.log") 2>&1
trap 'echo "$?" >"$out/exit"' EXIT
cd "$src/../../.."
kit=$PWD/integration/openbpu4/baseline/u250
export ENABLE_IDX=0 ENABLE_FOLD=0 OB4_BUILD="$out"
if [[ $mode == folded ]]; then export ENABLE_FOLD=1; fi
echo "mode=$mode flow=$flow ENABLE_FOLD=$ENABLE_FOLD ENABLE_IDX=0"
date -u
hostname
vivado -version
verilator --version
mapfile -t rtl <rtl/openbpu4/baseline/files.f
sha256sum "${rtl[@]}" rtl/openbpu4/baseline/files.f "$kit"/* \
    "$kit"/../{prepare-fpu.sh,vortex-fpu.patch} "$src"/{physical.sh,check_reports.py} >"$out/sources.sha256"
if [[ $flow == ooc ]]; then
    "$kit/../prepare-fpu.sh"
    sha256sum "$out/VortexFPU.sv"
    vivado -mode batch -source "$kit/ooc.tcl" -log "$out/vivado.log" -journal "$out/vivado.jou" \
        -tclargs "$mode" "$out"
    python3 "$src/check_reports.py" "$out" synth "$mode"
    if [[ $mode == engine ]]; then python3 "$src/check_reports.py" "$out" routed engine; fi
else
    v++ --version
    platforminfo --platform xilinx_u250_gen3x16_xdma_4_1_202210_1
    export OB4_E14=$flow
    "$kit/build.sh"
    build=$out
    if [[ $mode == folded ]]; then build=$out/folded; fi
    ip=$build/u250_ip
    sha256sum "$build/VortexFPU.sv" "$ip"/{openbpu4_xrt.xo,openbpu4.xclbin,kernel.xml} > "$out/images.sha256"
    xclbinutil --info --input "$ip/openbpu4.xclbin" >"$out/image.txt"
    xclbinutil --input "$ip/openbpu4.xclbin" --dump-section "SYSTEM_METADATA:RAW:$ip/reports/final.system.json"
    cp "$ip/_x/link/int/automation_summary_pre_synthesis.txt" "$ip/reports/final.connections.txt"
    python3 "$src/check_reports.py" "$ip/reports" final "$mode"
fi
