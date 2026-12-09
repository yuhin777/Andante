#!/usr/bin/env bash
# Run from a case-sensitive checkout. Use ENABLE_IDX=1 for the extended hierarchy.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
cd "$repo"
tb=test/openbpu4_baseline
idx_tb=test/openbpu4_andante
kit=integration/openbpu4/baseline
idx=${ENABLE_IDX:-0}
[[ $idx == 0 || $idx == 1 ]] || { echo "ENABLE_IDX must be 0 or 1" >&2; exit 2; }
feature="-GENABLE_IDX=1'b$idx"
out=${OB4_BUILD:-"$repo/build/openbpu4-baseline"}
if [[ $idx == 1 ]]; then out="$out/idx"; fi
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
        verilator --lint-only --assert --top-module "$top" "$feature" "${sources[@]}"
        echo "PASS lint $top"
    done
}

pe_count() {
    prepare
    local top cores
    for top in openbpu4_cluster_top openbpu4_xrt; do
        cores=4
        if [[ $top == openbpu4_xrt ]]; then cores=2; fi
        verilator --xml-only --assert --xml-output "$out/$top.xml" \
            --top-module "$top" "$feature" "${sources[@]}"
        python3 "$tb/check_pe.py" "$out/$top.xml" "$cores"
    done
}

bench() {
    local source=$1 name=$2
    shift 2
    local dir="$out/$name" top=${source##*/}
    top=${top%.sv}
    verilator --binary --timing "${common[@]}" --top-module "$top" --Mdir "$dir" \
        "${sources[@]}" "$source" "$@"
    "$dir/V$top"
}

unit() {
    prepare
    bench "$tb/tb_fpu.sv" fpu
    bench "$tb/tb_fpu.sv" fpu-shared "-GSHARE_PES=1'b1"
    bench "$tb/tb_simt_fp.sv" simt-fp "$feature"
    bench "$tb/tb_simt_fp.sv" simt-fp-shared "$feature" "-GSHARE_PES=1'b1"
    bench "$tb/tb_mul_lane.sv" mul-lane
    bench "$tb/tb_lsu_decode.sv" lsu-decode
    bench "$tb/tb_l1d_parallel.sv" l1d-parallel
    bench "$tb/tb_smem_parallel.sv" smem-parallel "$feature"
    bench "$tb/tb_router_parallel.sv" router-parallel "$feature"
    bench "$tb/tb_control.sv" control "$feature"
    bench "$tb/tb_cache.sv" cache "$feature"
    bench "$tb/tb_amo.sv" amo
    bench "$tb/tb_tensor.sv" tensor4 -GDOT_P=4 "$feature"
    bench "$tb/tb_tensor.sv" tensor2 -GDOT_P=2 "$feature"
    if [[ $idx == 1 ]]; then
        for p in 2 4; do
            bench "$idx_tb/tb_idx_compute.sv" "compute$p" -GDOT_P="$p"
            bench "$idx_tb/tb_idx_storage.sv" "storage$p" -GDOT_P="$p"
        done
    fi
}

fp_diff() {
    prepare
    # Use the SoftFloat revision from Vortex v3.0. Build the RISC-V
    # specialization privately, regardless of the source tree's build flags.
    local pin=b51ef8f3201669b2288104c28546fc72532a1ea4
    local src=${SOFTFLOAT_SOURCE:-${VORTEX_SOURCE:-$repo/build/vortex}/third_party/softfloat}
    local sf="$out/softfloat-$pin" dir shared
    if [[ -z ${SOFTFLOAT_SOURCE:-} && ! -e "$src/.git" ]]; then
        src="$out/softfloat.git"
        if [[ ! -d $src ]]; then
            git clone --bare https://github.com/ucb-bar/berkeley-softfloat-3.git "$src"
        fi
    fi
    mkdir -p "$sf"
    git -C "$src" archive "$pin" | tar xf - -C "$sf"
    make -C "$sf/build/Linux-x86_64-GCC" -j "${JOBS:-8}" SPECIALIZE_TYPE=RISCV
    for shared in 0 1; do
        dir="$out/fp-diff-$shared"
        verilator --cc --exe --build "${common[@]}" --top-module openbpu4_simt_fpu \
            "-GSHARE_PES=1'b$shared" --Mdir "$dir" -CFLAGS "-std=c++17 -I$sf/source/include" \
            -LDFLAGS "$sf/build/Linux-x86_64-GCC/softfloat.a" \
            "${sources[@]}" "$repo/$tb/fpu_diff.cpp"
        "$dir/Vopenbpu4_simt_fpu"
    done
    # Exercise the exact seven-stage, constant-opcode leaf through bubbles.
    verilator --cc --exe --build "${common[@]}" -fno-gate --top-module tb_idx_fp \
        --Mdir "$out/idx-fp-diff" -CFLAGS "-std=c++17 -I$sf/source/include" \
        -LDFLAGS "$sf/build/Linux-x86_64-GCC/softfloat.a" "$out/VortexFPU.sv" \
        "$repo/$idx_tb/tb_idx_fp.sv" "$repo/$idx_tb/idx_fp_diff.cpp"
    "$out/idx-fp-diff/Vtb_idx_fp"
}

profile() {
    local n=$1 p=4 l2=262144
    if [[ $n == 2 ]]; then p=2; l2=131072; fi
    local dir="$out/core$n" top=openbpu4_cluster_top
    local sim="$dir/V$top" images="$out/images$n"
    prepare
    verilator --cc --build "${common[@]}" --top-module "$top" --Mdir "$dir" \
        "$feature" -GNUM_CORES="$n" -GDOT_P="$p" -GL2_BYTES="$l2" "${sources[@]}" \
        --exe "$repo/$tb/cluster.cpp" -CFLAGS "-DTEST_CORES=$n -DTEST_IDX=$idx"
    "$sim" faults
    bash "$tb/smoke/build.sh" "$images/smoke"
    "$sim" smoke "$images/smoke" "$dir/smoke.bin"
    python3 "$tb/smoke/check.py" "$images/smoke" "$dir/smoke.bin" --cores "$n"
    for mode in shared distinct; do
        bash "$kit/msa/build.sh" "$images/$mode" "$mode"
        "$sim" msa "$images/$mode" "$dir/$mode.bin" +expect-ld16=42 +expect-st16=1
        python3 "$kit/msa/check.py" "$images/$mode" "$dir/$mode.bin" --cores "$n"
        if [[ $idx == 1 ]]; then
            bash "$kit/msa/build.sh" "$images/$mode-idx" "$mode" idx
            cmp "$images/$mode/ddr.bin" "$images/$mode-idx/ddr.bin"
            cmp "$images/$mode/oracle.bin" "$images/$mode-idx/oracle.bin"
            "$sim" idx "$images/$mode-idx" "$dir/$mode-idx.bin" +expect-ld16=18 +expect-st16=0
            python3 "$kit/msa/check.py" "$images/$mode-idx" "$dir/$mode-idx.bin" --cores "$n"
            cmp "$dir/$mode.bin" "$dir/$mode-idx.bin"
        fi
    done
    cmp "$images/shared/code.bin" "$images/distinct/code.bin"
    if [[ $idx == 1 ]]; then
        cmp "$images/shared-idx/code.bin" "$images/distinct-idx/code.bin"
        bash "$idx_tb/run_jobs.sh" "$sim" "$images/jobs" "$n"
    fi
}

u250() {
    prepare
    bench "$tb/tb_u250.sv" u250 "$feature"
}

# Replay the same validated images via AXI-Lite through the packaged top.
# The preload-only bench above deliberately prohibits DDR writes.
xrt() {
    local name
    local names=(shared distinct)
    if [[ $idx == 1 ]]; then names+=(shared-idx distinct-idx); fi
    prepare
    verilator --cc --build "${common[@]}" --top-module openbpu4_xrt --Mdir "$out/xrt" \
        "$feature" "${sources[@]}" --exe "$repo/$tb/xrt.cpp" -CFLAGS "-DTEST_IDX=$idx"
    "$out/xrt/Vopenbpu4_xrt" "$out/images2" "$out/xrt"
    for name in "${names[@]}"; do
        cmp "$out/core2/$name.bin" "$out/xrt/$name.bin"
    done
}

case "${1:-all}" in
    lint) lint ;;
    pe-count) pe_count ;;
    unit) unit ;;
    fp-diff) fp_diff ;;
    single) profile 1 ;;
    sim) profile 4 ;;
    fpga) profile 2; u250; xrt ;;
    u250) u250 ;;
    all) lint; unit; profile 1; profile 4; profile 2; u250; xrt ;;
    *) echo "usage: $0 [lint|pe-count|unit|fp-diff|single|sim|fpga|u250|all]" >&2; exit 2 ;;
esac
