#!/usr/bin/env bash
set -euo pipefail
mkdir -p data
gpu_uuid=$(python -c "import torch; print(f'GPU-{torch.cuda.get_device_properties(0).uuid}')")
fields=timestamp,name,driver_version,pstate,clocks.sm,clocks.mem,power.draw,utilization.gpu,memory.used
nvidia-smi -i "$gpu_uuid" --query-gpu="$fields" --format=csv -lms 200 > data/timing-clocks.csv &
sampler=$!
trap 'kill "$sampler" 2>/dev/null || true; wait "$sampler" 2>/dev/null || true' EXIT
python -u run.py time "$@"
