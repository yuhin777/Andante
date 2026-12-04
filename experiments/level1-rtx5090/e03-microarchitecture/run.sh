#!/usr/bin/env bash
set -euo pipefail
dest=${1:-results}
mkdir -p "$dest"
cuda=${CUDA_HOME:-/usr/local/cuda-13.2}
if [[ -d "$cuda/bin" ]]; then
    nvcc="$cuda/bin/nvcc"
    cuobjdump="$cuda/bin/cuobjdump"
else
    nvcc=nvcc
    cuobjdump=cuobjdump
fi
if [[ "${CUDA_VISIBLE_DEVICES:-}" =~ ^GPU- ]]; then
    gpu_uuid=${CUDA_VISIBLE_DEVICES%%,*}
elif [[ "${CUDA_VISIBLE_DEVICES:-}" =~ ^[0-9]+ ]]; then
    gpu_uuid=$(nvidia-smi -i "${CUDA_VISIBLE_DEVICES%%,*}" --query-gpu=uuid --format=csv,noheader | head -n1)
else
    gpu_uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader | head -n1)
fi
"$nvcc" -std=c++17 -gencode arch=compute_120a,code=sm_120a -O3 -Xptxas=-v calibration.cu -o calibration 2>"$dest/build.log"
"$cuobjdump" --dump-sass calibration | gzip -n >"$dest/sass.txt.gz"
{
    date -u
    uname -sr
    hostname
    "$nvcc" --version
    nvidia-smi -i "$gpu_uuid" --query-gpu=name,uuid,driver_version,pci.bus_id,memory.total,clocks.max.sm,clocks.max.memory --format=csv
    sha256sum calibration.cu calibration run.sh
} >"$dest/environment.txt"
nvidia-smi -i "$gpu_uuid" --query-gpu=timestamp,pstate,clocks.sm,clocks.mem,utilization.gpu,power.draw,temperature.gpu --format=csv -lms 100 >"$dest/clocks.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
./calibration >"$dest/samples.csv" 2>"$dest/validation.log"
