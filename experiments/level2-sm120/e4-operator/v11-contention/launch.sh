#!/bin/bash
set -eu -o pipefail
mkdir out
monitor=""
finish() {
    local err=$?
    if [[ -n "$monitor" ]]; then
        kill "$monitor" || true
        wait "$monitor" || true
    fi
    echo "$err" > out/exit
    (cd out && find . -type f ! -name SHA256SUMS | LC_ALL=C sort | xargs sha256sum > SHA256SUMS)
    exit 0
}
trap finish EXIT
nvidia-smi > out/before.txt
nvcc -std=c++17 -O3 --shared -Xcompiler -fPIC -arch=sm_120 -L/usr/local/cuda-13.2/lib64/stubs green.cu -lcuda -o green.so
for n in 8 64; do
   nvcc -std=c++17 -O3 --shared -Xcompiler -fPIC -arch=sm_120 -DGRID=$n -Xptxas=-v reader.cu -o reader$n.so
   cuobjdump -res-usage reader$n.so > out/resources$n.txt
done
nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,temperature.gpu,power.draw,utilization.gpu --format=csv -lms 120 > out/monitor.csv &
monitor=$!
python -B -u measure.py "$1"
python -B -u publish.py "$1"
nvidia-smi > out/after.txt
