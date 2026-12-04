#!/usr/bin/env bash
set -euo pipefail
point=$1
out=$2
indexer_so=$3
cuda=${CUDA_HOME:-/usr/local/cuda-13.2}
if [[ -d "$cuda/bin" ]]; then
    nvcc="$cuda/bin/nvcc"
    cuobjdump="$cuda/bin/cuobjdump"
else
    nvcc=nvcc
    cuobjdump=cuobjdump
fi
mkdir -p "$out"
"$nvcc" -std=c++17 -O3 -gencode arch=compute_120a,code=sm_120a selection_prefix.cu -o "$out/prefix"
"$cuobjdump" --dump-sass "$out/prefix" | gzip -n > "$out/prefix.sass.gz"
"$cuobjdump" --dump-sass "$indexer_so" | python inspect_selection.py | gzip -n > "$out/indexer-opcodes.csv.gz"
sha256sum "$indexer_so" selection_prefix.cu gather_replay.py > "$out/sources.sha256"
"$out/prefix" > "$out/prefix.csv"
python gather_replay.py "$point" --output "$out/gather.json"
if [[ "${SKIP_NCU:-0}" == "1" ]]; then
    printf '%s\n' "SKIP_NCU=1: skipped Nsight Compute counter collection (unprivileged container ERR_NVGPUCTRPERM)" > "$out/ncu-status.txt"
    exit 0
fi
ncu=${NCU:-ncu}
metrics=sm__cycles_elapsed.avg,sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__bytes_op_read.sum,dram__bytes_op_write.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed,lts__t_sector_hit_rate.pct,lts__t_sectors_op_read.sum,lts__t_sectors_op_write.sum,lts__throughput.avg.pct_of_peak_sustained_elapsed,sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed,smsp__inst_executed.sum
"$ncu" --profile-from-start off --clock-control none --cache-control none --metrics "$metrics" -f -o "$out/indexer" python gather_replay.py "$point" --output "$out/gather.json" --profile-index
"$ncu" --import "$out/indexer.ncu-rep" --csv --page raw --print-units base > "$out/raw-counters.csv"
python ../e01-full-batch/counters.py --long-index-only "$out/raw-counters.csv" "$out/indexer-metrics.csv"
