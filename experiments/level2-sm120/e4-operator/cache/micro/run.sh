#!/bin/bash
set -euo pipefail
if [[ $# != 3 || ! $1 =~ ^(5080|5090)$ || ! $2 =~ ^(train|test)$ || ! $3 =~ ^(time|profile)$ ]]; then
    echo 'bash run.sh 5080|5090 train|test time|profile' >&2
    exit 1
fi
board=$1
cohort=$2
pass=$3
seed=${SEED:-1222}
out=${OUT:-output/$board-$cohort-$pass}
mkdir -p "$(dirname "$out")"
mkdir "$out"
cp cache.cu run.sh design.py "$out/"
cd "$out"
printf '%s %s %s %s\n' "$board" "$cohort" "$pass" "$seed" > args.txt
python3 -B design.py "$cohort" "$seed" > design.txt
nvidia-smi -q > before.txt
nvcc --version > compiler.txt
nvcc -O3 -arch=sm_120 -std=c++17 -lineinfo -Xptxas=-v cache.cu -o cache
cuobjdump -res-usage cache > resources.txt
if command -v nvdisasm >/dev/null; then
    cuobjdump -sass cache > cache.sass
fi
if [[ $pass == time ]]; then
    ./cache "$board" time "$seed" design.txt > time.csv
else
    ncu=${NCU:-/opt/nvidia/nsight-compute/2026.2.1/ncu}
    "$ncu" --version > version.txt
    # Freeze offsets and arithmetic durations across application replay passes.
    ./cache "$board" pilot "$seed" design.txt > pilot.csv
    "$ncu" --profile-from-start off --replay-mode application --cache-control none --clock-control none \
        --metrics lts__t_sectors_op_read.sum,lts__t_sectors_op_write.sum,dram__bytes_op_read.sum,dram__bytes_op_write.sum \
        --csv --page raw --log-file counters.csv ./cache "$board" profile "$seed" design.txt > order.csv
fi
nvidia-smi -q > after.txt
