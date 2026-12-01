#!/usr/bin/env bash
# Run from matrix-load with the CUDA 13.2 toolkit on PATH.
set -euo pipefail
out=${1:?pass a fresh output directory}
mkdir "$out"
out=$(realpath "$out")
nvcc --version > "$out/nvcc.txt"
nvcc -std=c++17 -O3 -DACCESS=2 -Xptxas -v -cudart shared \
    -gencode arch=compute_120a,code=sm_120a -gencode arch=compute_120a,code=compute_120a \
    attention_bandwidth.cu -o "$out/bw2" 2>"$out/ptxas.txt"
sha256sum attention_bandwidth.cu > "$out/source.sha256"
(cd "$out" && sha256sum bw2 > binary.sha256)
