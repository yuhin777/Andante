#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results
cuda=${CUDA_HOME:-/usr/local/cuda-13.2}
nvcc=$([[ -x "$cuda/bin/nvcc" ]] && echo "$cuda/bin/nvcc" || echo nvcc)
gpu_uuid=$(python -c "import torch; print(f'GPU-{torch.cuda.get_device_properties(0).uuid}')")
fields=timestamp,name,driver_version,pstate,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu
nvidia-smi -i "$gpu_uuid" --query-gpu="$fields" --format=csv -lms 200 >results/device.csv &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
"$nvcc" --version >results/compiler.txt
python -u measure.py --output results "$@"
