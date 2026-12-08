#!/usr/bin/env bash
set -euo pipefail
out=$1
mkdir "$out"
cp "$(dirname "$0")/independent.cu" "$out/"
cd "$out"
{ nvidia-smi -q; nvcc --version; sha256sum independent.cu; } > environment.txt
nvcc -O3 -std=c++17 -arch=sm_120 -Xptxas=-v independent.cu -o independent 2>build.log
cuobjdump -sass independent | gzip > independent.sass.gz
./independent > independent.csv 2>validation.log
sha256sum independent.cu independent.csv validation.log independent.sass.gz > SHA256SUMS
