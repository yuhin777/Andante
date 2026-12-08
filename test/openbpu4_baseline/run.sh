#!/usr/bin/env bash
# Run from a case-sensitive checkout on the RTX 5080.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
cd "$repo"
tb=test/openbpu4_baseline
kit=integration/openbpu4/baseline
out=${OB4_BUILD:-"$repo/build/openbpu4-baseline"}
mkdir -p "$out"
export OB4_BUILD=$(cd "$out" && pwd)
out=$OB4_BUILD
fpu="$out/OpenBPU4Float.v"
sources=(-f rtl/openbpu4/baseline/files.f)
common=(--assert --output-split 18000 --output-split-cfuncs 300 -j "${JOBS:-8}")

prepare() {
    if [[ ! -s $fpu || $kit/OpenBPU4Float.scala -nt $fpu ||
          $kit/generate-fpu.sh -nt $fpu || integration/openbpu4/openbpu3.patch -nt $fpu ]]; then
        "$kit/generate-fpu.sh"
    fi
}

lint() {
    prepare
    for top in openbpu4_core_top openbpu4_cluster_top openbpu4_xrt; do
        verilator --lint-only --assert --top-module "$top" "${sources[@]}" "$fpu"
        echo "PASS lint $top"
    done
}

bench() {
    local top=$1 name=$2
    shift 2
    local dir="$out/$name"
    verilator --binary --timing "${common[@]}" --top-module "$top" --Mdir "$dir" \
        "${sources[@]}" "$tb/$top.sv" "$@"
    "$dir/V$top"
}

unit() {
    bench tb_control control
    bench tb_cache cache
    bench tb_amo amo
    bench tb_tensor tensor4 -GDOT_P=4
    bench tb_tensor tensor2 -GDOT_P=2
}

profile() {
    local n=$1 p=4 l2=262144
    if [[ $n == 2 ]]; then p=2; l2=131072; fi
    local dir="$out/core$n" top=openbpu4_cluster_top
    local sim="$dir/V$top" images="$out/images$n"
    prepare
    verilator --cc --build "${common[@]}" --top-module "$top" --Mdir "$dir" \
        -GNUM_CORES="$n" -GDOT_P="$p" -GL2_BYTES="$l2" "${sources[@]}" "$fpu" \
        --exe "$repo/$tb/cluster.cpp" -CFLAGS "-DTEST_CORES=$n"
    "$sim" faults
    bash "$tb/smoke/build.sh" "$images/smoke"
    "$sim" smoke "$images/smoke" "$dir/smoke.bin"
    python3 "$tb/smoke/check.py" "$images/smoke" "$dir/smoke.bin" --cores "$n"
    for mode in shared distinct; do
        bash "$kit/msa/build.sh" "$images/$mode" "$mode"
        "$sim" msa "$images/$mode" "$dir/$mode.bin"
        python3 "$kit/msa/check.py" "$images/$mode" "$dir/$mode.bin" --cores "$n"
    done
    cmp "$images/shared/code.bin" "$images/distinct/code.bin"
}

u250() {
    prepare
    bench tb_u250 u250 "$fpu"
}

case "${1:-all}" in
    lint) lint ;;
    unit) unit ;;
    single) profile 1 ;;
    sim) profile 4 ;;
    fpga) profile 2; u250 ;;
    u250) u250 ;;
    all) lint; unit; profile 1; profile 4; profile 2; u250 ;;
    *) echo "usage: $0 [lint|unit|single|sim|fpga|u250|all]" >&2; exit 2 ;;
esac
