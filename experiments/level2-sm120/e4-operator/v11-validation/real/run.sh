#!/bin/bash
set -eu -o pipefail
mkdir out
finish() {
    local err=$?
    echo "$err" > out/exit
    (cd out && find . -type f ! -name SHA256SUMS | LC_ALL=C sort | xargs sha256sum > SHA256SUMS)
    # Archive diagnostic artifacts even if a child failed. The reducer checks exit.
    exit 0
}
trap finish EXIT
nvidia-smi > out/before.txt
nvcc -O3 -std=c++17 -arch=sm_120 --shared -Xcompiler -fPIC -Xptxas=-v proxy.cu -o proxy.so
cuobjdump -res-usage proxy.so > out/resources.txt
if command -v nvdisasm >/dev/null; then cuobjdump -sass proxy.so | gzip -n > out/proxy.sass.gz; fi
ncu=/opt/nvidia/nsight-compute/2026.2.1/ncu
"$ncu" --version > out/ncu.txt
"$ncu" --query-metrics | grep -wE 'lts__t_sectors_op_read_lookup_hit|lts__t_sectors_op_read|lts__t_sectors_op_write|dram__bytes_op_read|dram__bytes_op_write' > out/metrics.txt
metrics=$(python -B -c 'import design; print(",".join(design.METRICS.values()))')
python -B -u measure.py "$1" time
"$ncu" --replay-mode app-range --cache-control none --clock-control none \
    --metrics "$metrics" --csv --page raw --log-file out/counters.csv \
    "$(command -v python)" -B -u measure.py "$1" counter
gzip -n out/counters.csv
nvidia-smi > out/after.txt
