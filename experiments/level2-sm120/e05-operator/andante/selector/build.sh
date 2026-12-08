#!/usr/bin/env bash
# Stage score.h from the model next to merge.cpp or pass its parent directory.
set -euo pipefail
cd "$(dirname "$0")"
model=${1:-.}
nvcc -std=c++17 -O3 -gencode arch=compute_120a,code=sm_120a \
    -Xcompiler=-fPIC -c fma.cu -o fma.o
g++ -std=c++17 -O3 -march=native -fPIC -ffp-contract=off -fopenmp \
    -I"$model" -c merge.cpp -o merge.o
nvcc --shared -cudart shared -Xcompiler=-fopenmp fma.o merge.o -o rank.so
