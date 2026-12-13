#!/usr/bin/env bash
set -euo pipefail
if [[ $# -gt 1 || ($# -eq 1 && $1 != --package-only) ]]; then
    echo "usage: $0 [--package-only]" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../../.."
export ENABLE_IDX=${ENABLE_IDX:-0}
[[ $ENABLE_IDX == 0 || $ENABLE_IDX == 1 ]] || { echo "ENABLE_IDX must be 0 or 1" >&2; exit 2; }
export ENABLE_FOLD=${ENABLE_FOLD:-0}
[[ $ENABLE_FOLD =~ ^[01]$ && $ENABLE_FOLD$ENABLE_IDX != 11 ]] || {
    echo "Set at most one of ENABLE_FOLD and ENABLE_IDX to 1" >&2
    exit 2
}
export OB4_BUILD=${OB4_BUILD:-"$PWD/build/openbpu4-baseline"}
if [[ $ENABLE_IDX == 1 ]]; then OB4_BUILD="$OB4_BUILD/idx"; fi
if [[ $ENABLE_FOLD == 1 ]]; then OB4_BUILD="$OB4_BUILD/folded"; fi
"$here/../prepare-fpu.sh"
OB4_BUILD=$(cd "$OB4_BUILD" && pwd)
out="$OB4_BUILD/u250_ip"
mkdir -p "$out"
vivado -mode batch -source "$here/package.tcl" -log "$out/vivado.log" -journal "$out/vivado.jou"
if [[ ${1:-} == --package-only ]]; then exit 0; fi
cd "$out"
pre="$here/place.tcl"
hooks=()
if [[ -n ${OB4_E14:-} ]]; then
    [[ $ENABLE_IDX == 0 && ($OB4_E14 == default || $OB4_E14 == split) ]] || exit 2
    mode=native
    if [[ $ENABLE_FOLD == 1 ]]; then mode=folded; fi
    reports=$out/reports
    mkdir "$reports"
    pre="$reports/pre.tcl"
    {
        echo "source {$here/reports.tcl}"
        echo "write_checkpoint {$reports/before-hints.dcp}"
        if [[ $OB4_E14 == split ]]; then
            echo "source {$here/split.tcl}"
            echo "ob4::split {$reports}"
        else
            echo "source {$here/place.tcl}"
        fi
    } > "$pre"
    hook() {
        local step=$1 stage=$2
        # Preserve expensive implementation results on a diagnostic error.
        # The acceptance check rejects incomplete or failed evidence.
        cat > "$reports/$stage.tcl" <<EOF
source {$here/reports.tcl}
if {[catch {ob4::linked {$reports} $stage $mode}]} {
    set failure [open {$reports/$stage.error} w]
    puts \$failure \$::errorInfo
    close \$failure
    puts stderr \$::errorInfo
}
EOF
        hooks+=(--vivado.prop "run.impl_1.STEPS.$step=$reports/$stage.tcl")
    }
    hook PLACE_DESIGN.TCL.POST placed
    hook ROUTE_DESIGN.TCL.POST routed
    hook WRITE_BITSTREAM.TCL.PRE final
    hooks+=(--save-temps)
fi
v++ --link --target hw --platform xilinx_u250_gen3x16_xdma_4_1_202210_1 \
    --connectivity.nk openbpu4_xrt:1:openbpu4_xrt_1 \
    --connectivity.sp 'openbpu4_xrt_1.m_axi_gmem:DDR[0]' \
    --clock.freqHz 50000000:openbpu4_xrt_1.ap_clk \
    --vivado.prop "run.impl_1.STEPS.PLACE_DESIGN.TCL.PRE=$pre" "${hooks[@]}" \
    -o openbpu4.xclbin openbpu4_xrt.xo
