#!/usr/bin/env bash
set -euo pipefail
binary=$(realpath "${1:?pass the native binary}")
out=${2:?pass a fresh output directory}
mkdir "$out"
cd "$out"
nsys --version > nsys.txt
sha256sum "$binary" > binary.sha256
export TZ=UTC
nvidia-smi --query-gpu=timestamp,utilization.gpu,pstate,clocks.sm,clocks.mem,power.draw \
    --format=csv -lms 20 > clocks.csv &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true' EXIT
for loops in 4 16 128 256; do
    nsys profile --sample=none --cpuctxsw=none --trace=cuda -o "loops-$loops" \
        bash -c 'date -u "+start %s.%N"; "$1" 1 "$2" && date -u "+stop %s.%N"' \
        bench "$binary" "$loops" > "loops-$loops.log"
    nsys export --type sqlite -o "loops-$loops.sqlite" "loops-$loops.nsys-rep"
done
