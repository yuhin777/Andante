#!/usr/bin/env bash
# Run from a case-sensitive checkout. Use ENABLE_FOLD=1 for the extended hierarchy.
set -euo pipefail
repo=$(cd "$(dirname "$0")/../../.." && pwd)
cd "$repo"
tb=openbpu4/test/core
kit=openbpu4/tools
fold=${ENABLE_FOLD:-0}
[[ $fold == 0 || $fold == 1 ]] || { echo "ENABLE_FOLD must be 0 or 1" >&2; exit 2; }
feature="-GENABLE_FOLD=1'b$fold"
out=${OB4_BUILD:-"$repo/build/openbpu4"}
if [[ $fold == 1 ]]; then out="$out/folded"; fi
mkdir -p "$out"
export OB4_BUILD=$(cd "$out" && pwd)
out=$OB4_BUILD
sources=("$out/VortexFPU.sv" -f openbpu4/rtl/files.f)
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
    local top cores ext
    # Verilator 5.046 exports an elaborated module graph instead of XML.
    if verilator --help 2>&1 | grep -F -- '--json-only-output' >/dev/null; then
        ext=json
    else
        ext=xml
    fi
    for top in openbpu4_cluster_top openbpu4_xrt; do
        cores=4
        if [[ $top == openbpu4_xrt ]]; then cores=2; fi
        if [[ $ext == json ]]; then
            verilator --json-only --assert --json-only-output "$out/$top.json" \
                --json-only-meta-output "$out/$top.meta.json" --Mdir "$out" \
                --top-module "$top" "$feature" "${sources[@]}"
        else
            verilator --xml-only --assert --xml-output "$out/$top.xml" \
                --top-module "$top" "$feature" "${sources[@]}"
        fi
        python3 -B "$tb/check_pe.py" "$out/$top.$ext" "$cores"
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
    bench "$tb/tb_l2_shared.sv" l2-shared "-GFold=1'b$fold"
    bench "$tb/tb_amo.sv" amo
    bench "$tb/tb_tensor.sv" tensor4 -GDOT_P=4
    bench "$tb/tb_tensor.sv" tensor2 -GDOT_P=2 "-GSHARE_FP4=1'b$fold"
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
    # Exercise the Folded scorer's seven-stage MUL/MADD and ADD leaf configurations.
    verilator --cc --exe --build "${common[@]}" -fno-gate --top-module tb_score_fp \
        --Mdir "$out/score-fp-diff" -CFLAGS "-std=c++17 -I$sf/source/include" \
        -LDFLAGS "$sf/build/Linux-x86_64-GCC/softfloat.a" "$out/VortexFPU.sv" \
        "$repo/$tb/tb_score_fp.sv" "$repo/$tb/score_fp_diff.cpp"
    "$out/score-fp-diff/Vtb_score_fp"
}

# The broad ISA smoke image uses eight warps, FP64 and AMOs. Exercise
# this diagnostic profile on both cluster and XRT pins. Lint, PE counts,
# tb_u250 and the packaged target keep the XRT attention defaults.
smoke_params=("-GATTENTION_ONLY=1'b0" "-GENABLE_K32=1'b0" "-GENABLE_DIRECT=1'b0" "-GENABLE_VEC=1'b0")

profile() {
    local n=$1 p=4 l2=262144
    if [[ $n == 2 ]]; then p=2; l2=131072; fi
    local dir="$out/core$n" top=openbpu4_cluster_top
    local sim="$dir/V$top" images="$out/images$n"
    prepare
    verilator --cc --build "${common[@]}" --top-module "$top" --Mdir "$dir" \
        "$feature" "${smoke_params[@]}" -GNUM_CORES="$n" -GDOT_P="$p" -GL2_BYTES="$l2" "${sources[@]}" \
        --exe "$repo/$tb/cluster.cpp" -CFLAGS "-DTEST_CORES=$n -DTEST_FOLD=$fold"
    "$sim" faults
    bash "$tb/smoke/build.sh" "$images/smoke"
    "$sim" smoke "$images/smoke" "$dir/smoke.bin"
    python3 "$tb/smoke/check.py" "$images/smoke" "$dir/smoke.bin" --cores "$n"
}

u250() {
    prepare
    bench "$tb/tb_u250.sv" u250 "$feature"
}

# Replay the same validated image via AXI-Lite through the packaged top.
# The preload-only bench above deliberately prohibits DDR writes.
xrt() {
    prepare
    verilator --cc --build "${common[@]}" --top-module openbpu4_xrt --Mdir "$out/xrt" \
        "$feature" "${smoke_params[@]}" "${sources[@]}" --exe "$repo/$tb/xrt.cpp" -CFLAGS "-DTEST_FOLD=$fold"
    "$out/xrt/Vopenbpu4_xrt" "$out/images2/smoke" "$out/xrt/smoke.bin"
    cmp "$out/core2/smoke.bin" "$out/xrt/smoke.bin"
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
