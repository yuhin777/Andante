#!/usr/bin/env bash
# Run in the E1 directory with the pinned CUDA environment active.
set -euo pipefail
out=${1:-data/context-sweep}
nsys=${NSYS:-nsys}
mkdir -p "$out/profiles"
gpu_uuid=$(python -c "import torch; print(f'GPU-{torch.cuda.get_device_properties(0).uuid}')")
fields=timestamp,pstate,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu,memory.used
nvidia-smi -i "$gpu_uuid" --query-gpu="$fields" --format=csv -lms 500 > "$out/telemetry.csv" &
monitor=$!
trap 'kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true' EXIT
sha256sum batch.py prep.py reference.py run.py sweep.py context_sweep.sh > "$out/drivers.sha256"
"$nsys" --version > "$out/nsys-version.txt"
measure() {
    python -u sweep.py --batch "$1" --length-k "$2" --output "$out"
}
# The largest point must pass validation and both full-batch graph timings first.
measure 32 256
for batch in 1 32; do
    for k in 4 8 16 32 64 96 128 256; do
        if [[ $batch != 32 || $k != 256 ]]; then measure "$batch" "$k"; fi
    done
done
for batch in 1 32; do
    for k in 4 8 16 32 64 96 128 256; do
        prefix="$out/profiles/b${batch}-h${k}k"
        "$nsys" profile --force-overwrite=true --sample=none --cpuctxsw=none --trace=cuda \
            --capture-range=cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node \
            -o "$prefix" python -u sweep.py --batch "$batch" --length-k "$k" --output "$out" --nsys
        "$nsys" export --type sqlite --force-overwrite=true --output "$prefix.sqlite" "$prefix.nsys-rep"
        gzip -nf "$prefix.sqlite"
    done
done
