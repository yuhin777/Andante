#!/usr/bin/env bash
# Exercise the bound hierarchy with the original arithmetic and memory tests.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export OB4_BUILD=${OB4_BUILD:-$PWD/build/sram-test}
out=$OB4_BUILD/bound
integration/openbpu4/baseline/prepare-fpu.sh --if-needed
python3 "$here/bind.py" --out "$out" "$@"
sources=("$OB4_BUILD/VortexFPU.sv" "$out/sram_model.sv" -f "$out/files.f")
common=(--assert --output-split 18000 --output-split-cfuncs 300 --build-jobs "${JOBS:-2}")
base=test/openbpu4_baseline
tests=$PWD/test/openbpu4_andante

for fold in 0 1; do
    verilator --lint-only --assert --top-module tb_folded "-GENABLE_FOLD=1'b$fold" \
        "${sources[@]}" "$out/tb_folded.sv"
    echo "PASS bound replay lint ENABLE_FOLD=$fold"
done
run_bench() {
    local file=$1
    shift
    local name=${file##*/}
    name=${name%.sv}
    verilator --binary --timing "${common[@]}" --top-module "$name" --Mdir "$OB4_BUILD/$name" \
        "${sources[@]}" "$file" "$@"
    "$OB4_BUILD/$name/V$name"
}

run_cpp() {
    local name=$1 driver=$2
    shift 2
    verilator --cc --exe --build "${common[@]}" -CFLAGS "-std=c++17 -ffp-contract=off" \
        --top-module "$name" --Mdir "$OB4_BUILD/$name" "${sources[@]}" "$@" "$driver"
    "$OB4_BUILD/$name/V$name"
}

run_cpp openbpu4_fold_select "$tests/engine/select.cpp"
run_cpp tb_score "$tests/score/score.cpp" "$tests/score/tb_score.sv"
run_cpp tb_fold_engine "$tests/engine/engine.cpp" "$tests/engine/tb_fold_engine.sv"
"$OB4_BUILD/tb_fold_engine/Vtb_fold_engine" --service
run_bench "$tests/control/tb_fold_l2.sv"
run_bench "$base/tb_cache.sv"
run_bench "$base/tb_l1d_parallel.sv"
run_bench "$base/tb_smem_parallel.sv"
run_bench "$base/tb_tensor.sv" -GDOT_P=2
