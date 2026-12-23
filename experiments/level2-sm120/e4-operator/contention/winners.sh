#!/bin/bash
set -euo pipefail
sha256sum -c inputs.sha256
mkdir output
cp pair.cu winners.cuh winners.sh origins.csv winners.txt inputs.sha256 scope.md output/
nvidia-smi -q > output/before.txt
flags=(-O3 -arch=sm_120 -std=c++17 -lineinfo -Xptxas=-v -DWINNERS)
if [[ $1 == 5080 ]]; then
    nvcc "${flags[@]}" -DPROFILE pair.cu -o pair
    ncu=/opt/nvidia/nsight-compute/2026.2.1/ncu
    "$ncu" --version > output/version.txt
    "$ncu" --profile-from-start off --replay-mode application --cache-control none --clock-control none \
        --metrics lts__t_sectors_op_read.sum,lts__t_sectors_op_write.sum,dram__bytes_op_read.sum,dram__bytes_op_write.sum \
        --csv --page raw --log-file output/counters.csv ./pair 0 < winners.txt > output/order.csv
else
    nvcc "${flags[@]}" pair.cu -o pair
    ./pair 1225 < winners.txt > output/order.csv
fi
if [[ $1 == 5080 ]] && ! command -v nvdisasm >/dev/null; then
    cuobjdump -res-usage pair > output/resources.txt
else
    cuobjdump -sass pair > output/pair.sass
fi
nvidia-smi -q > output/after.txt
