#!/usr/bin/env bash
# Pin the qualified dual-core recipes. A successful build never programs a card.
set -euo pipefail
usage() {
    echo "Usage: [ENABLE_FOLD=0|1] [OB4_BUILD=DIR] $0 [--package-only|--link|--route|--verify|--image]"
    echo "Default: all five stages for Native then Andante. Use a fresh output root."
}
if [[ $# == 1 && $1 == --help ]]; then usage; exit 0; fi
if (( $# > 1 )); then usage >&2; exit 2; fi
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../.." && pwd)
if [[ -n ${VORTEX_SOURCE:-} && $VORTEX_SOURCE != /* ]]; then
    export VORTEX_SOURCE=$PWD/$VORTEX_SOURCE
fi
arms=(native andante)
if [[ -n ${ENABLE_FOLD+x} ]]; then
    case $ENABLE_FOLD in
        0) arms=(native);;
        1) arms=(andante);;
        *) usage >&2; exit 2;;
    esac
fi
case ${1-all} in
    all) stages=(xo link route verify image);;
    --package-only) stages=(xo);;
    --link|--route|--verify|--image) stages=("${1#--}");;
    *) usage >&2; exit 2;;
esac
base=${OB4_BUILD:-"$repo/build"}
mkdir -p "$base/u250"
base=$(cd "$base/u250" && pwd -P)
platform=_x/link/vivado/vpl/.local/hw_platform
opt=_x/link/vivado/vpl/prj/prj.runs/impl_1/level0_wrapper_opt.dcp
shell=$platform/hw_bb_locked.dcp
args=(--link --target hw --platform xilinx_u250_gen3x16_xdma_4_1_202210_1
      --connectivity.nk openbpu4_xrt:1:openbpu4_xrt_1
      --connectivity.sp 'openbpu4_xrt_1.m_axi_gmem:DDR[0]'
      --clock.freqHz 40000000:openbpu4_xrt_1.ap_clk -s)

link_hw() {
    v++ "${args[@]}" "$@" -o openbpu4.xclbin openbpu4_xrt.xo
}
sources() (
    cd "$repo"
    sha256sum openbpu4/rtl/files.f openbpu4/tools/{prepare-fpu.sh,vortex-fpu.patch}
    xargs sha256sum <openbpu4/rtl/files.f
    cd "$run"
    sha256sum VortexFPU.sv
)
check_inputs() {
    sources | cmp sources.sha256 -
    sha256sum --strict --quiet -c xo.sha256
    (cd "$here"; sha256sum --strict --quiet -c "$run/scripts.sha256")
    [[ $(cat arm) == "$arm" ]]
    if [[ $arm == native ]]; then peer=andante; else peer=native; fi
    if [[ -e $base/$peer/sources.sha256 ]]; then
        cmp sources.sha256 "$base/$peer/sources.sha256"
        cmp scripts.sha256 "$base/$peer/scripts.sha256"
    fi
}
check_route() {
    check_inputs
    sha256sum --strict --quiet -c link.sha256 route.sha256
}
build_arm() (
    run=$base/$arm
    if [[ $arm == native ]]; then export ENABLE_FOLD=0; else export ENABLE_FOLD=1; fi
    export OB4_BUILD=$run
    if [[ ${stages[0]} == xo ]]; then mkdir "$run"; fi
    cd "$run"
    exec 9<.
    flock -n 9
    for stage in "${stages[@]}"; do
        echo "U250 $arm $stage in $run"
        case $stage in
        xo)
            (cd "$here"; sha256sum build.sh *.tcl clock.py audit.py synth.xdc) >scripts.sha256
            echo "$arm" >arm
            "$repo/openbpu4/tools/prepare-fpu.sh"
            sources >sources.sha256
            vivado -mode batch -source "$here/package.tcl" -log package.log -journal package.jou
            test -s u250_ip/openbpu4_xrt.xo
            cp u250_ip/openbpu4_xrt.xo openbpu4_xrt.xo
            unzip -p openbpu4_xrt.xo openbpu4_xrt/kernel.xml >xo.xml
            sha256sum arm openbpu4_xrt.xo xo.xml sources.sha256 scripts.sha256 >xo.sha256
            check_inputs
            ;;
        link)
            check_inputs
            test ! -e _x
            link_hw --to_step vpl.config_hw_runs
            python3 "$here/clock.py" _x/link
            link_hw --from_step vpl.synth --to_step vpl.impl.opt_design
            check_inputs
            test -s "$opt" && test -s "$shell" || exit 1
            sha256sum "$opt" "$shell" "$platform/tcl_hooks/postopt.tcl" >link.sha256
            ;;
        route)
            check_inputs
            sha256sum --strict --quiet -c link.sha256
            mkdir route
            (cd route; vivado -mode batch -source "$here/implement.tcl" \
                -tclargs "$run/$opt" "$run/$platform" "$arm")
            test -f route/reports.complete && test -s route/routed.dcp || exit 1
            sha256sum route/routed.dcp route/*.rpt route/*.tsv route/reports.complete >route.sha256
            check_route
            ;;
        verify)
            check_route
            mkdir verify
            (cd verify; vivado -mode batch -source "$here/compare.tcl" \
                -tclargs "$run/$shell" "$run/route/routed.dcp")
            test -f verify/comparison.complete && test -s verify/comparison.rpt || exit 1
            python3 "$here/audit.py" route
            check_route
            sha256sum verify/comparison.{rpt,complete} route.sha256 link.sha256 xo.sha256 scripts.sha256 >verify/manifest.tmp
            mv verify/manifest.tmp verified.sha256
            ;;
        image)
            sha256sum --strict --quiet -c verified.sha256
            check_route
            test ! -e openbpu4.xclbin
            mkdir metadata
            link_hw --reuse_impl "$run/route/routed.dcp"
            # Vitis reuses the link directory. Check the imported DCP and emitted partition.
            check_inputs
            sha256sum --strict --quiet -c route.sha256 verified.sha256
            xclbinutil --input openbpu4.xclbin --info >metadata/info.txt
            for section in PARTITION_METADATA IP_LAYOUT CONNECTIVITY MEM_TOPOLOGY CLOCK_FREQ_TOPOLOGY; do
                xclbinutil --input openbpu4.xclbin --dump-section "$section:JSON:metadata/$section.json"
            done
            xclbinutil --input openbpu4.xclbin --dump-section EMBEDDED_METADATA:RAW:metadata/embedded.xml
            xclbinutil --input openbpu4.xclbin --dump-section BITSTREAM:RAW:metadata/partition.bit
            python3 "$here/audit.py" image >metadata/image.tmp
            mv metadata/image.tmp image.json
            sha256sum openbpu4.xclbin image.json >metadata/manifest.tmp
            mv metadata/manifest.tmp image.sha256
            ;;
        esac
    done
)
for arm in "${arms[@]}"; do build_arm; done
