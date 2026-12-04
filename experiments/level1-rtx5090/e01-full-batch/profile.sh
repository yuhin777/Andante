#!/usr/bin/env bash
set -euo pipefail
nsys=${NSYS:-nsys}
ncu=${NCU:-ncu}
mkdir -p data
for shape in b1-h32k b1-h128k b4-h32k b4-h128k; do
    "$nsys" profile -f true --sample=none --cpuctxsw=none --trace=cuda,nvtx \
        --capture-range=cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node \
        -o "data/$shape" python -u run.py nsys --case "$shape"
    "$nsys" export --type sqlite --force-overwrite=true --output "data/$shape.sqlite" "data/$shape.nsys-rep"
done

if [[ "${SKIP_NCU:-0}" == "1" ]]; then
    printf '%s\n' "SKIP_NCU=1: skipped Nsight Compute counter collection (unprivileged container ERR_NVGPUCTRPERM)" > data/ncu-status.txt
    exit 0
fi

# Capture all kernels in one full eager call at application clocks.
metrics=sm__cycles_elapsed.avg,sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__bytes_op_read.sum,dram__bytes_op_write.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,lts__t_sector_hit_rate.pct,lts__t_sectors_op_read.sum,lts__t_sectors_op_write.sum,lts__throughput.avg.pct_of_peak_sustained_elapsed,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,smsp__inst_executed.sum
"$ncu" --profile-from-start off --clock-control none --cache-control none \
    --target-processes all \
    --metrics "$metrics" -f -o data/b1-h128k-counters python -u run.py ncu --case b1-h128k
"$ncu" --import data/b1-h128k-counters.ncu-rep --csv --page raw --print-units base > data/b1-h128k-counters.csv
python counters.py data/b1-h128k-counters.csv data/b1-h128k-metrics.csv
