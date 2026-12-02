#!/usr/bin/env bash
# Collect scheduler counters for one captured two-CTA kernel on the native GPU.
set -euo pipefail
bin=$(realpath "${1:?path to existing query-zero attention_row executable}")
cap=$(realpath "${2:?path to seed-713 capture}")
mkdir "${3:?new output directory}"
cd "$3"
export LD_LIBRARY_PATH=/usr/local/cuda-13.2/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
ldd "$bin" > runtime.txt
grep -E 'libcudart\.so.* => /usr/local/cuda-13.2/' runtime.txt >/dev/null
ncu=${NCU:-/opt/nvidia/nsight-compute/2026.2.1/ncu}
metrics=smsp__inst_executed.sum,smsp__warps_active.sum,smsp__inst_issued.sum
for reason in barrier short_scoreboard long_scoreboard mio_throttle math_pipe_throttle selected not_selected wait; do
    metrics+=,smsp__warp_issue_stalled_${reason}_per_warp_active.pct
done
sha256sum "$bin" "$cap/out.bin" > identity.sha256
"$ncu" --version > version.txt
"$ncu" --clock-control none --cache-control all --kernel-name-base demangled \
    --kernel-name 'regex:sparse_mla_prefill_mg_dual_kernel' --launch-count 1 \
    --metrics "$metrics" -o row "$bin" "$cap" > application.log 2>&1
grep -Fxq 'PASS all 64 heads of the first query' application.log
"$ncu" --import row.ncu-rep --page raw --csv --print-units base > counters.csv
"$ncu" --clock-control none --cache-control all --kernel-name-base demangled \
    --kernel-name 'regex:sparse_mla_prefill_mg_dual_kernel' --launch-count 1 \
    --metrics inst_executed,thread_inst_executed_true -o source "$bin" "$cap" > source.log 2>&1
grep -Fxq 'PASS all 64 heads of the first query' source.log
"$ncu" --import source.ncu-rep --page source --print-source sass \
    --metrics inst_executed,thread_inst_executed_true --csv | gzip -n > source.csv.gz
