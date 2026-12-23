#!/bin/bash
set -euo pipefail
mkdir output
nvidia-smi -q > output/before.txt
nvcc -O3 -arch=sm_120 -std=c++17 -lineinfo -Xptxas=-v pair.cu -o pair
cuobjdump -sass pair > output/pair.sass
cp pair.cu run.sh *.txt output/
for input in "$@"; do
    ./pair "${SEED:-1222}" < "$input.txt" > "output/$input.csv"
    nvidia-smi -q > "output/after-$input.log"
done
