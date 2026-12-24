#!/usr/bin/env bash
set -euo pipefail
mkdir output
cp scan.cu design.py run.sh output/
cd output
date -u --iso-8601=ns > start.txt
python3 -B design.py
sha256sum scan.cu design.py run.sh design.csv design.txt > inputs.sha256
nvidia-smi -q > before.txt
nvcc --version > compiler.txt
nvcc -O3 -lineinfo -arch=sm_120 -std=c++17 -Xptxas=-v scan.cu -o scan
cuobjdump -res-usage scan > resources.txt
./scan time 122445 > time.csv
ncu=/opt/nvidia/nsight-compute/2026.2.1/ncu
"$ncu" --version > profiler.txt
"$ncu" --replay-mode app-range --cache-control none --clock-control none \
  --metrics lts__t_sectors_op_read.sum,lts__t_sectors_op_write.sum,dram__bytes_op_read.sum,dram__bytes_op_write.sum \
  --csv --page raw --log-file counters.csv ./scan order 122446 > order.csv
nvidia-smi -q > after.txt
date -u --iso-8601=ns > end.txt
gzip -n counters.csv time.csv order.csv
sha256sum *.gz scan > outputs.sha256
