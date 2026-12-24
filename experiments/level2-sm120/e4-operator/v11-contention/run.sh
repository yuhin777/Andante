#!/bin/bash
set -eu -o pipefail
mkdir out
finish() {
    local err=$?
    echo "$err" > out/exit
    (cd out && find . -type f ! -name SHA256SUMS | LC_ALL=C sort | xargs sha256sum > SHA256SUMS)
    exit 0
}
trap finish EXIT
nvidia-smi > out/before.txt
nvcc -std=c++17 -O3 --shared -Xcompiler -fPIC -arch=sm_120 -L/usr/local/cuda-13.2/lib64/stubs green.cu -lcuda -o green.so
python -B -u smoke.py
nvidia-smi > out/after.txt
