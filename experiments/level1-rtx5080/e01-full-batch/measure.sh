#!/usr/bin/env bash
set -euo pipefail
mkdir -p data
fields=timestamp,name,driver_version,pstate,clocks.sm,clocks.mem,power.draw,utilization.gpu,memory.used
nvidia-smi --query-gpu="$fields" --format=csv -lms 200 > data/timing-clocks.csv &
sampler=$!
trap 'kill "$sampler" 2>/dev/null || true; wait "$sampler" 2>/dev/null || true' EXIT
python -u run.py time "$@"
