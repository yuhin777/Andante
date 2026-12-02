#!/usr/bin/env bash
# Replay the FlashGPU-Sim artifact's original launch-1 GEMM kernels and FP16 data.
set -euo pipefail
if [[ $# != 1 || ! -d $1 ]]; then
    echo 'Usage: run-gemm.sh <existing empty output directory>' >&2
    exit 2
fi
out=$(cd -- "$1" && pwd -P)
kit=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
data=$kit/payload/gemm
ncu=${NCU:-ncu}
if [[ -n $(ls -A -- "$out") ]]; then
    echo "GEMM output directory must be empty: $out" >&2
    exit 2
fi
(cd -- "$data" && sha256sum --check SHA256SUMS) > "$out/payload-check.log"
common=(--replay-mode application --cache-control none --clock-control none --target-processes all)
selected=sm__cycles_elapsed.avg,sm__cycles_elapsed.avg.per_second,gpu__time_duration.sum,dram__cycles_elapsed.avg.per_second
paper=sm__cycles_elapsed.avg,sm__cycles_elapsed.avg.per_second,gpu__time_duration.avg,sm__throughput.avg.pct_of_peak_sustained_elapsed,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed,dram__bytes.sum,dram__bytes_read.sum,dram__bytes_write.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed

for shape in m1760_n16_k1760 m3072_n16_k1024; do
    exe=$data/$shape/launchers/harness_13_2
    dir=$out/$shape
    mkdir -- "$dir"
    for mode in selected-1 selected-2 selected-3 full-1; do
        case $mode in
            full-1) args=(--set full --metrics "$paper") ;;
            *) args=(--metrics "$selected") ;;
        esac
        echo "Profiling GEMM $shape ($mode)"
        if ! "$ncu" "${common[@]}" "${args[@]}" -o "$dir/$mode" "$exe" > "$dir/$mode.log" 2>&1; then
            tail -25 -- "$dir/$mode.log" >&2
            exit 1
        fi
        "$ncu" --import "$dir/$mode.ncu-rep" --page raw --csv --print-units base > "$dir/$mode.csv"
        python3 "$kit/gemm-row.py" "$out" "$shape" "$mode" >> "$out/summary.csv.partial"
    done
done
mv -- "$out/summary.csv.partial" "$out/summary.csv"
