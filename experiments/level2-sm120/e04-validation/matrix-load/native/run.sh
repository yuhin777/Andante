#!/usr/bin/env bash
# Run from matrix-load with the CUDA 13.2 toolkit on PATH.
set -euo pipefail
out=${1:?pass the benchmark build directory}
cd "$out"
sha256sum -c binary.sha256
cuobjdump --dump-sass bw2 > sass.txt
cuobjdump --dump-ptx bw2 > embedded.ptx
cuobjdump --dump-resource-usage bw2 > resources.txt
nvidia-smi --query-gpu=name,uuid,driver_version,pci.bus_id,clocks.max.sm,power.limit --format=csv > gpu.csv
nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv > processes.csv
export TZ=UTC
nvidia-smi --query-gpu=timestamp,utilization.gpu,pstate,clocks.sm,clocks.mem,power.draw \
    --format=csv -lms 20 > clocks.csv &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
# Vary length order across rounds to reduce bias from temperature and clock drift.
round=0
for lengths in '4 16 128 256' '256 128 16 4' '16 256 4 128' '128 4 256 16'; do
    round=$((round + 1))
    for loops in $lengths; do
        date -u "+start %s.%N round=$round loops=$loops"
        ./bw2 1 "$loops"
        date -u "+stop %s.%N round=$round loops=$loops"
    done
done > events.log
