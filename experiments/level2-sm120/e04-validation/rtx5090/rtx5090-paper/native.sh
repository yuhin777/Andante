#!/usr/bin/env bash
# Run in a new directory containing inputs/<shape>/{data,launchers}.
set -euo pipefail
export LD_LIBRARY_PATH="${CUDA12_LIBDIR:-/usr/local/cuda-12.8/lib64}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [[ ${1:-} == --rounds ]]; then
    for round in 1 2 3 4 5; do
        for src in inputs/m*; do
            "$src/launchers/kernel_tma_gemm_launch1" > "$round-$(basename "$src").log"
        done
    done
    exit 0
fi
nsys profile --trace=cuda --sample=none --cpuctxsw=none --trace-fork-before-exec=true \
    -o rounds --stats=false bash "$0" --rounds
nsys export -t sqlite -o rounds.sqlite rounds.nsys-rep
