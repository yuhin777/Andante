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
sources=("$out/VortexFPU.sv" -f rtl/openbpu4/baseline/files.f)
# Verilator 5.020 can abort when tearing down its parallel elaboration pool.
# Keep C++ compilation parallel and use the default single elaboration job.
common=(--assert --output-split 18000 --output-split-cfuncs 300 --build-jobs "${JOBS:-8}")

prepare() {
    "$kit/prepare-fpu.sh" --if-needed
}

lint() {
    prepare
    for top in openbpu4_core_top openbpu4_cluster_top openbpu4_xrt; do
        verilator --lint-only --assert --top-module "$top" "${sources[@]}"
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
    prepare
    bench tb_fpu fpu
    bench tb_control control
    bench tb_cache cache
    bench tb_amo amo
    bench tb_tensor tensor4 -GDOT_P=4
    bench tb_tensor tensor2 -GDOT_P=2
}

fp_diff() {
    prepare
    # Use the SoftFloat revision from Vortex v3.0. Build the RISC-V
    # specialization privately, regardless of the source tree's build flags.
    local pin=b51ef8f3201669b2288104c28546fc72532a1ea4
    local src=${SOFTFLOAT_SOURCE:-${VORTEX_SOURCE:-$repo/build/vortex}/third_party/softfloat}
    local sf="$out/softfloat-$pin" dir="$out/fp-diff"
    if [[ -z ${SOFTFLOAT_SOURCE:-} && ! -e "$src/.git" ]]; then
        src="$out/softfloat.git"
        if [[ ! -d $src ]]; then
            git clone --bare https://github.com/ucb-bar/berkeley-softfloat-3.git "$src"
        fi
    fi
    mkdir -p "$sf"
    git -C "$src" archive "$pin" | tar xf - -C "$sf"
    make -C "$sf/build/Linux-x86_64-GCC" -j "${JOBS:-8}" SPECIALIZE_TYPE=RISCV
    verilator --cc --exe --build "${common[@]}" --top-module openbpu4_simt_fpu \
        --Mdir "$dir" -CFLAGS "-std=c++17 -I$sf/source/include" \
        -LDFLAGS "$sf/build/Linux-x86_64-GCC/softfloat.a" \
        "${sources[@]}" "$repo/$tb/fpu_diff.cpp"
    "$dir/Vopenbpu4_simt_fpu"
}

profile() {
    local n=$1 p=4 l2=262144
    if [[ $n == 2 ]]; then p=2; l2=131072; fi
    local dir="$out/core$n" top=openbpu4_cluster_top
    local sim="$dir/V$top" images="$out/images$n"
    prepare
    verilator --cc --build "${common[@]}" --top-module "$top" --Mdir "$dir" \
        -GNUM_CORES="$n" -GDOT_P="$p" -GL2_BYTES="$l2" "${sources[@]}" \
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
    bench tb_u250 u250
}

case "${1:-all}" in
    lint) lint ;;
    unit) unit ;;
    fp-diff) fp_diff ;;
    single) profile 1 ;;
    sim) profile 4 ;;
    fpga) profile 2; u250 ;;
    u250) u250 ;;
    all) lint; unit; profile 1; profile 4; profile 2; u250 ;;
    *) echo "usage: $0 [lint|unit|fp-diff|single|sim|fpga|u250|all]" >&2; exit 2 ;;
esac
