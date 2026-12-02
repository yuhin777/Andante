#!/usr/bin/env bash
# Run the captured E4 first query on native SM120 with the original attention executable.
set -euo pipefail
base=$(cd "$(dirname "$0")" && pwd)
payload=$base/payload/e4
out=$(realpath "${1:?results/e4 directory}")
mkdir -p "$out"
bin=$payload/attention_row
nsys=${NSYS:-nsys}
ncu=${NCU:-ncu}
export LC_ALL=C
unset TRACE_ROW
(cd "$payload" && sha256sum -c SHA256SUMS) >"$out/payload-check.txt"
ldd "$bin" >"$out/runtime.txt"
grep -E 'libcudart\.so\.13 => /' "$out/runtime.txt" >/dev/null || {
    echo "Missing native libcudart.so.13. Select the CUDA 13.2 runtime before running E4." >&2
    exit 1
}
for seed in 713 714; do
    cap=$payload/seed-$seed
    folder=$out/seed-$seed
    mkdir "$folder"
    cd "$folder"
    echo "Running E4 first-query validation, cold timing and cycle counters for seed $seed."
    "$bin" "$cap" >events.log 2>&1 || { cat events.log >&2; exit 1; }
    TRACE_ROW=1 "$nsys" profile -t cuda -s none --cpuctxsw=none --cuda-graph-trace=node \
        -c cudaProfilerApi --capture-range-end=stop -o trace "$bin" "$cap" >profile.log 2>&1 || {
        cat profile.log >&2
        exit 1
    }
    "$nsys" export --type sqlite -o trace.sqlite trace.nsys-rep >export.log 2>&1 || {
        cat export.log >&2
        exit 1
    }
    python3 "$payload/extract_trace.py" trace.sqlite >activity.csv
    # Each selected attention node follows the executable's 192 MiB sweep.
    TRACE_ROW=1 "$ncu" --replay-mode application --graph-profiling node --profile-from-start off \
        --clock-control none --cache-control none --kernel-name-base demangled \
        --kernel-name 'regex:sparse_mla_prefill_mg_dual_kernel' --launch-count 3 \
        --metrics sm__cycles_elapsed.avg,gpu__time_duration.avg \
        -o row "$bin" "$cap" >ncu.log 2>&1 || { cat ncu.log >&2; exit 1; }
    "$ncu" --import row.ncu-rep --page raw --csv --print-units base >ncu.csv
done
python3 "$base/summarize-e4.py" "$out"
