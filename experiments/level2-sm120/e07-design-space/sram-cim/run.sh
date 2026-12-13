#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 1 && "$#" != 2 ]] || [[ $# == 2 && $2 != --native ]]; then
    echo "Usage: bash run.sh OUTPUT_DIRECTORY [--native]" >&2
    exit 2
fi
src=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$1"
out=$(cd "$1" && pwd)
scores=()
if [[ $# == 2 ]]; then
    nvcc -gencode=arch=compute_120a,code=sm_120a -std=c++17 -O2 \
        "$src/native.cu" -o "$out/native"
    "$out/native" "$out/scores.bin" "$out/admissions.csv" | tee "$out/native.log"
    scores=("$out/scores.bin")
fi
verilator --version
for top in q_slice shortlist; do
    test=shortlist_test
    if [[ $top == q_slice ]]; then test=slice_test; fi
    flags=(--top-module "$top" --assert -Wall "$src/$top.sv")
    if [[ $top == shortlist ]]; then flags+=("$src/record_cim.sv"); fi
    verilator --lint-only "${flags[@]}"
    verilator --cc --exe --build -j "${JOBS:-3}" --Mdir "$out/obj_$top" \
        "${flags[@]}" "$src/$test.cpp"
    if [[ $top == q_slice ]]; then
        "$out/obj_$top/V$top" | tee "$out/$top.log"
    else
        "$out/obj_$top/V$top" "${scores[@]}" | tee "$out/$top.log"
    fi
done
