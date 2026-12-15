#!/usr/bin/env bash
# Check the full design hierarchy without mapping the complete device.
set -euo pipefail
cd "$(dirname "$0")/../.."
root=$PWD
out=${OB4_BUILD:-"$root/build/openbpu4-baseline"}
mkdir -p "$out"
export OB4_BUILD=$(cd "$out" && pwd)
out=$OB4_BUILD
vivado_check() {
    local top=$1 fold=$2 action=$3 dir
    dir="$out/synth-$top-$fold"
    mkdir -p "$dir"
    vivado -mode batch -nojournal -log "$dir/$action.log" -source test/openbpu4_baseline/synth.tcl \
        -tclargs "$top" "$fold" "$action"
}

case "${1:-all}" in
    vivado|vivado-full)
        integration/openbpu4/baseline/prepare-fpu.sh --if-needed
        for fold in 0 1; do
            if [[ $1 == vivado-full ]]; then
                vivado_check openbpu4_xrt "$fold" synth
            else
                vivado_check openbpu4_xrt "$fold" elab
            fi
        done
        vivado_check openbpu4_fold_engine 1 synth
        exit 0 ;;
    all) targets=(openbpu4_iram openbpu4_tc_commit_tracker openbpu4_counters
                  openbpu4_l1d_cache openbpu4_l2_cache openbpu4_simt_core
                  openbpu4_cmd_router openbpu4_tmem_fabric openbpu4_smem_fabric) ;;
    fpu) targets=(openbpu4_simt_fpu) ;;
    *) echo "usage: $0 [all|fpu|vivado|vivado-full]" >&2; exit 2 ;;
esac
integration/openbpu4/baseline/prepare-fpu.sh --if-needed
tools=/OpenROAD-flow-scripts/tools/install/yosys
run() {
    docker run --rm -v "$root:/design:ro" -v "$out:/generated:ro" -w /design \
        --entrypoint "$tools/bin/yosys" openroad/orfs:latest \
        -m "$tools/share/yosys/plugins/slang.so" -Q -p "$1" </dev/null
}
src="-DSYNTHESIS /generated/VortexFPU.sv -f rtl/openbpu4/baseline/files.f"
for top in openbpu4_cluster_top openbpu4_xrt; do
    run "read_slang --ast-compilation-only --top $top $src" >"$out/$top.elab.log"
    echo "PASS elaboration $top"
done
run "read_slang --best-effort-hierarchy --no-proc --top openbpu4_xrt $src; \
     hierarchy -check -top openbpu4_xrt; stat" >"$out/openbpu4_xrt.hierarchy.log"
echo "PASS XRT hierarchy and process import"
for top in "${targets[@]}"; do
    run "read_slang --top $top $src; \
         synth_xilinx -family xcup -noiopad -noclkbuf -top $top; \
         check -assert; stat" >"$out/$top.xcup.log"
    echo "PASS UltraScale+ synthesis $top"
    awk '
        /^=== / {
            cells = ""
            rams = ""
        }
        /Number of cells:/ {
            cells = $0
            gsub(/^[[:space:]]+|[[:space:]]+$/, "", cells)
            gsub(/[[:space:]]+/, " ", cells)
            rams = ""
        }
        /^[[:space:]]*[0-9]+[[:space:]]+cells[[:space:]]*$/ {
            cells = "Number of cells: " $1
        }
        /^[[:space:]]*(RAM|URAM)/ {
            line = $0
            gsub(/^[[:space:]]+|[[:space:]]+$/, "", line)
            gsub(/[[:space:]]+/, " ", line)
            rams = (rams ? rams ", " : "") line
        }
        /^[[:space:]]*[0-9]+[[:space:]]+(RAM|URAM)/ {
            rams = (rams ? rams ", " : "") $2 " " $1
        }
        END {
            printf "  %s; RAM: %s\n", (cells ? cells : "Number of cells: unknown"), (rams ? rams : "none")
        }
    ' "$out/$top.xcup.log"
done
