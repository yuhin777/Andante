#!/usr/bin/env bash
# Both builds see the same ranks, priority stalls and replay stream.
set -euo pipefail
usage() {
    echo "Usage: bash run.sh OUTPUT_DIRECTORY [--native | --scores FILE]" >&2
    exit 2
}
[[ $# -ge 1 ]] || usage
src=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$1"
out=$(cd "$1" && pwd)
shift
scores=()
case "$#" in
    0) ;;
    1)
        [[ $1 == --native ]] || usage
        nvcc -gencode=arch=compute_120a,code=sm_120a -std=c++17 -O2 \
            "$src/native.cu" -o "$out/native"
        "$out/native" "$out/scores.bin" | tee "$out/native.log"
        scores=("$out/scores.bin")
        ;;
    2)
        [[ $1 == --scores && -r $2 ]] || usage
        scores=("$2")
        ;;
    *) usage ;;
esac

verilator --version
for mode in cam sram; do
    if [[ $mode == cam ]]; then use_cam=1; else use_cam=0; fi
    flags=(--top-module radix_match "-GUSE_CAM=1'b$use_cam" --assert -Wall
           --unroll-count 2048 --unroll-stmts 65536
           "$src/match_bank.sv" "$src/rank_bank.sv" "$src/radix_match.sv")
    verilator --lint-only "${flags[@]}"
    verilator --cc --exe --build -j "${JOBS:-3}" --Mdir "$out/obj_$mode" \
        "${flags[@]}" "$src/verify.cpp"
    "$out/obj_$mode/Vradix_match" "${scores[@]}" | tee "$out/$mode.log"
done
cmp "$out/cam.log" "$out/sram.log"
