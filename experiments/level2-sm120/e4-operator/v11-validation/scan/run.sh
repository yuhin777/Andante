#!/usr/bin/env bash
set -euo pipefail
[[ $# == 1 && ( $1 == smoke || $1 == test ) ]] || exit 2
mkdir output
cp scan.cu design.py run.sh output/
cd output
date -u --iso-8601=ns > start.txt
echo "$1" > panel.txt
python3 -B design.py "$1" design
sha256sum scan.cu design.py run.sh panel.txt design/* > inputs.sha256
nvidia-smi -q > before.txt
nvcc --version > compiler.txt
nvcc -O3 -lineinfo -arch=sm_120 -std=c++17 -Xptxas=-v scan.cu -o scan
cuobjdump -res-usage scan > resources.txt
ncu=/opt/nvidia/nsight-compute/2026.2.1/ncu
"$ncu" --version > profiler.txt
"$ncu" --query-metrics | grep -E 'lts__t_sector' > available.txt
m=lts__t_sectors_op_read.sum,lts__t_sectors_op_write.sum,dram__bytes_op_read.sum,dram__bytes_op_write.sum
if grep -qw lts__t_sectors_op_read_lookup_hit available.txt; then
  m=$m,lts__t_sectors_op_read_lookup_hit.sum
elif grep -qw lts__t_sector_op_read_hit_rate available.txt; then
  m=$m,lts__t_sector_op_read_hit_rate.pct
elif grep -qw lts__t_sector_hit_rate available.txt; then
  m=$m,lts__t_sector_hit_rate.pct
fi
echo "$m" > metrics.txt
./scan time 122491 > time.csv
"$ncu" --replay-mode app-range --cache-control none --clock-control none \
  --metrics "$m" --csv --page raw --log-file counters.csv ./scan order 122492 > order.csv
nvidia-smi -q > after.txt
date -u --iso-8601=ns > end.txt
gzip -n counters.csv time.csv order.csv
sha256sum *.gz scan metrics.txt > outputs.sha256
