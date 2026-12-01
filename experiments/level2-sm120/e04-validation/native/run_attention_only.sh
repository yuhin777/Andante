#!/usr/bin/env bash
# Build against the full replay's attention object and run both saved E4 fixtures.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
object=$(realpath "${1:?Full replay attention.o}")
captures=$(realpath "${2:?Parent of seed-713 and seed-714}")
out=$(realpath -m "${3:?Output directory}")
cuda=${CUDA_INSTALL_PATH:-/usr/local/cuda-13.2}
mkdir -p "$out"
for seed in 713 714; do
    python3 "$src/../replay/verify_capture.py" "$captures/seed-$seed" >"$out/capture-$seed.json"
    cmp "$captures/seed-$seed/manifest.json" "$src/results/seed-$seed/manifest.json"
done
"$cuda/bin/nvcc" -std=c++17 -O3 -arch=sm_120a -cudart shared -Xlinker --wrap=cudaLaunchKernel \
    "$src/attention_only.cu" "$object" -o "$out/attention_only"
"$cuda/bin/nvcc" --version >"$out/compiler.txt"
sha256sum "$object" "$src/attention_only.cu" "$out/attention_only" >"$out/identity.sha256"
ldd "$out/attention_only" >"$out/runtime.txt"
nvidia-smi --query-gpu=index,name,uuid,pci.bus_id,driver_version --format=csv >"$out/devices.csv"
for seed in 713 714; do
    TZ=UTC nvidia-smi --query-gpu=timestamp,uuid,clocks.sm,clocks.mem --format=csv -lms 10 \
        >"$out/clocks-$seed.csv" &
    monitor=$!
    trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
    "$out/attention_only" "$captures/seed-$seed" >"$out/seed-$seed.log"
    kill "$monitor"
    wait "$monitor" || true
    trap - EXIT
done
