#!/usr/bin/env bash
# Front-end and coarse synthesis checks. No technology or timing assumptions.
set -euo pipefail
cd "$(dirname "$0")/../../.."
export OB4_BUILD=${OB4_BUILD:-$PWD/build/openbpu4-folded}
mkdir -p "$OB4_BUILD"
OB4_BUILD=$(cd "$OB4_BUILD" && pwd)
integration/openbpu4/baseline/prepare-fpu.sh --if-needed
out="$OB4_BUILD/synth"
mkdir -p "$out"
tools=/OpenROAD-flow-scripts/tools/install/yosys
image=$(docker image inspect --format '{{.Id}}' "${ORFS_IMAGE:-openroad/orfs:latest}")
echo "ORFS $image"
affinity=$(awk '/Cpus_allowed_list/ {print $2}' /proc/self/status)
run_yosys() {
    docker run --rm --network none --cpuset-cpus "$affinity" -v "$PWD:/design:ro" \
        -v "$OB4_BUILD:/generated:ro" -w /design --entrypoint "$tools/bin/yosys" "$image" \
        -m "$tools/share/yosys/plugins/slang.so" -Q -p "$1" </dev/null
}
src="-DSYNTHESIS /generated/VortexFPU.sv -f rtl/openbpu4/baseline/files.f"
# Inspect each layer in isolation. A register can survive optimization
# even when software cannot successfully write its address.
for folded in 0 1; do
    run_yosys "read_slang --best-effort-hierarchy --no-proc --top openbpu4_xrt \
        -G ENABLE_FOLD=$folded $src; hierarchy -check -top openbpu4_xrt; stat; \
        select openbpu4_u250_wrapper* openbpu4_cluster_top*; proc; opt -full; check -assert; \
        select -assert-count $folded openbpu4_u250_wrapper*/w:scan_rows_q %ci1 t:\$*dff* %i; \
        select -assert-count $folded openbpu4_cluster_top*/w:scan_rows_q %ci1 t:\$*dff* %i; \
        dump openbpu4_u250_wrapper*/w:scan_rows_q openbpu4_cluster_top*/w:scan_rows_q %u %x1" \
        >"$out/xrt-$folded.log"
    echo "PASS XRT process import ENABLE_FOLD=$folded row register per layer=$folded"
done
for top in openbpu4_fold_ctrl openbpu4_tmem_window openbpu4_tc_dot_array openbpu4_fold_engine; do
    # SAT sharing in Yosys 0.64+post can remove a shift driver while
    # leaving the mux in accum_decode with a constant zero shift.
    # Keep the arithmetic lanes independent and check all remaining nets.
    param=
    options=
    if [[ $top == openbpu4_tc_dot_array ]]; then param="-G DOT_P=2"; options=-noshare; fi
    run_yosys "read_slang --top $top $param $src; hierarchy -check -top $top; \
        synth -top $top $options -run begin:fine; check -assert; stat" >"$out/$top.log"
    echo "PASS coarse synthesis $top"
done
