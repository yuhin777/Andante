#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
out=${1:?Pass a new or empty output directory outside the source tree}
mkdir -p "$out"
test -z "$(ls -A "$out")" || { echo "Output directory must be empty" >&2; exit 1; }
sha256sum probes.cu summarize.py README.md run.sh > "$out/sources.sha256"
nvcc --version > "$out/nvcc.txt"
nvidia-smi --query-gpu=name,uuid,driver_version,clocks.sm,clocks.mem --format=csv > "$out/gpu.csv"
nvcc -std=c++17 -O3 -lineinfo -gencode arch=compute_120a,code=sm_120a -rdc=true -Xptxas=-v probes.cu -o "$out/probes" 2> >(tee "$out/build.log" >&2)
cuobjdump --dump-sass "$out/probes" > "$out/sass.txt"
"$out/probes" > "$out/samples.csv" 2> >(tee "$out/checks.log" >&2)
python3 -B summarize.py "$out/samples.csv" | tee "$out/summary.txt"
