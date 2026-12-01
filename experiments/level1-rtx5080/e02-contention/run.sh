#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p results
fields=timestamp,name,driver_version,pstate,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu
nvidia-smi --query-gpu="$fields" --format=csv -lms 200 >results/device.csv &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
nvcc --version >results/compiler.txt
python -u measure.py --output results "$@"
