#!/usr/bin/env bash
# Check the full design hierarchy without mapping the complete device.
set -euo pipefail
cd "$(dirname "$0")/../.."
root=$PWD
out=${OB4_BUILD:-"$root/build/openbpu4-baseline"}
mkdir -p "$out"
export OB4_BUILD=$(cd "$out" && pwd)
out=$OB4_BUILD
if [[ ! -s $out/OpenBPU4Float.v ]]; then
    integration/openbpu4/baseline/generate-fpu.sh
fi
tools=/OpenROAD-flow-scripts/tools/install/yosys
run() {
    docker run --rm -v "$root:/design:ro" -v "$out:/generated:ro" -w /design \
        --entrypoint "$tools/bin/yosys" openroad/orfs:latest \
        -m "$tools/share/yosys/plugins/slang.so" -Q -p "$1"
}
src="-DSYNTHESIS -f rtl/openbpu4/baseline/files.f /generated/OpenBPU4Float.v"
for top in openbpu4_cluster_top openbpu4_xrt; do
    run "read_slang --ast-compilation-only --top $top $src" >"$out/$top.elab.log"
    echo "PASS elaboration $top"
done
run "read_slang --best-effort-hierarchy --no-proc --top openbpu4_xrt $src; \
     hierarchy -check -top openbpu4_xrt; stat" >"$out/openbpu4_xrt.hierarchy.log"
echo "PASS XRT hierarchy and process import"
for top in openbpu4_iram openbpu4_tc_commit_tracker openbpu4_counters; do
    run "read_slang --top $top $src; \
         synth_xilinx -family xcup -noiopad -noclkbuf -top $top; \
         check -assert; stat" >"$out/$top.xcup.log"
    echo "PASS UltraScale+ synthesis $top"
done
