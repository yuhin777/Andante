#!/usr/bin/env bash
# Run one stage at a time. Store all artifacts outside this source directory.
set -euo pipefail
usage() {
    echo "usage: $0 link DIR {native|andante} {40|25} XO" >&2
    echo "       $0 implement DIR {spread|balance}" >&2
    echo "       $0 compare DIR {spread|balance}" >&2
    exit 2
}
[[ $# -ge 3 ]] || usage
here=$(cd "$(dirname "$0")" && pwd)
stage=$1
dir=$2
platform=_x/link/vivado/vpl/.local/hw_platform
opt=_x/link/vivado/vpl/prj/prj.runs/impl_1/level0_wrapper_opt.dcp
shell=$platform/hw_bb_locked.dcp
save_scripts() {
    (cd "$here" && sha256sum platform.tcl implement.tcl coverage.tcl compare.tcl clock.py run.sh)
}
if [[ $stage == link ]]; then
    [[ $# == 5 && $3 =~ ^(native|andante)$ && $4 =~ ^(40|25)$ && -s $5 ]] || usage
    mkdir -- "$dir"
    cp -- "$5" "$dir/openbpu4_xrt.xo"
    cd "$dir"
    dir_path=$PWD
    save_scripts >scripts.sha256
    printf '%s\n' "$3" "$4" >config
    sha256sum openbpu4_xrt.xo config >inputs.sha256
    args=(--link --target hw --platform xilinx_u250_gen3x16_xdma_4_1_202210_1
          --connectivity.nk openbpu4_xrt:1:openbpu4_xrt_1
          --connectivity.sp 'openbpu4_xrt_1.m_axi_gmem:DDR[0]'
          --clock.freqHz "$(( $4 * 1000000 )):openbpu4_xrt_1.ap_clk" -s)
    v++ "${args[@]}" --to_step vpl.config_hw_runs -o openbpu4.xclbin openbpu4_xrt.xo
    python3 "$here/clock.py" _x/link "$4"
    v++ "${args[@]}" --from_step vpl.synth --to_step vpl.impl.opt_design \
        -o openbpu4.xclbin openbpu4_xrt.xo
    sha256sum --strict -c inputs.sha256
    test -s "$opt" && test -s "$shell" || exit 1
    (cd "$here" && sha256sum --strict -c "$dir_path/scripts.sha256")
    sha256sum "$opt" "$shell" "$platform/tcl_hooks/postopt.tcl" >link.sha256
    exit 0
fi
[[ $# == 3 && $stage =~ ^(implement|compare)$ && $3 =~ ^(spread|balance)$ ]] || usage
cd "$dir"
sha256sum --strict -c inputs.sha256 link.sha256
arm=$(head -1 config)
mhz=$(tail -1 config)
root=$PWD
(cd "$here" && sha256sum --strict -c "$root/scripts.sha256")
if [[ $stage == implement ]]; then
    mkdir "$3"
    cd "$3"
    cp ../scripts.sha256 .
    vivado -mode batch -source "$here/implement.tcl" \
        -tclargs "$root/$opt" "$root/$platform" "$arm" "$mhz" "$3"
    (cd "$here" && sha256sum --strict -c "$root/$3/scripts.sha256")
    test -f reports.complete && test -s routed.dcp || exit 1
    sha256sum routed.dcp >routed.sha256
else
    cd "$3"
    (cd "$here" && sha256sum --strict -c "$root/$3/scripts.sha256")
    sha256sum --strict -c routed.sha256
    mkdir verify
    cd verify
    vivado -mode batch -source "$here/compare.tcl" \
        -tclargs "$root/$shell" "$root/$3/routed.dcp"
    test -s comparison.rpt && test -f comparison.complete || exit 1
    (cd "$here" && sha256sum --strict -c "$root/$3/scripts.sha256")
    (cd .. && sha256sum --strict -c routed.sha256)
fi
(cd "$root" && sha256sum --strict -c inputs.sha256 link.sha256)
