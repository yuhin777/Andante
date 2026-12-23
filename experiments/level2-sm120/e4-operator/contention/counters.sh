#!/bin/bash
set -euo pipefail
mkdir output
ncu=/opt/nvidia/nsight-compute/2026.2.1/ncu
"$ncu" --version > output/version.txt
nvidia-smi -q > output/before.txt
nvcc -O3 -arch=sm_120 -std=c++17 -DPROFILE -lineinfo -Xptxas=-v pair.cu -o pair
cp pair.cu counters.sh traffic.txt output/
"$ncu" --profile-from-start off --replay-mode application --cache-control none --clock-control none \
    --metrics lts__t_sectors_op_read.sum,lts__t_sectors_op_write.sum,dram__bytes_op_read.sum,dram__bytes_op_write.sum \
    --csv --page raw --log-file output/counters.csv ./pair 0 < traffic.txt > output/order.csv
nvidia-smi -q > output/after.txt
