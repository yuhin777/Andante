#!/usr/bin/env bash
set -euo pipefail
[[ $# == 1 && ( $1 == train || $1 == test ) ]] || exit 2
mkdir output
cp pair.cu design.py run.sh output/
cd output
echo "$1" > cohort.txt
date -u --iso-8601=ns > start.txt
python3 -B design.py "$1"
sha256sum pair.cu design.py run.sh design.csv design.txt > inputs.sha256
nvidia-smi -q > before.txt
nvcc --version > compiler.txt
nvcc -O3 -lineinfo -arch=sm_120 -std=c++17 -Xptxas=-v pair.cu -o pair
cuobjdump -res-usage pair > resources.txt
if command -v nvdisasm >/dev/null; then
  cuobjdump -sass pair > assembly.txt
else
  echo "nvdisasm unavailable, see compiler and resource reports" > assembly.txt
fi
./pair time 122401 > time.csv
./pair repeat 122402 > repeat.csv
ncu=/opt/nvidia/nsight-compute/2026.2.1/ncu
"$ncu" --version > profiler.txt
"$ncu" --replay-mode app-range --cache-control none --clock-control none \
  --metrics lts__t_sectors_op_read.sum,lts__t_sectors_op_write.sum,dram__bytes_op_read.sum,dram__bytes_op_write.sum \
  --csv --page raw --log-file counters.csv ./pair profile 122403 > order.csv
nvidia-smi -q > after.txt
date -u --iso-8601=ns > end.txt
gzip -n counters.csv assembly.txt
sha256sum *.csv *.gz offsets.txt pair > outputs.sha256
