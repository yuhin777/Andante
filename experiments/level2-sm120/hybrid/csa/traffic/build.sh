#!/usr/bin/env bash
# Keep all transformations in the new build directory.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
fi=$(realpath "${1:?FlashInfer root}")
mkdir "${2:?new build directory}"
cp "$here"/{*.py,*.cuh,invoke.cu,headers.sha256} "$2/"
cd "$2"
ln -s "$fi/include" include
sha256sum --check --quiet headers.sha256
python3 -B retain.py
for arm in stream aligned; do
    python3 -B joint.py "$arm"
    nvcc -std=c++17 -O3 --expt-relaxed-constexpr --use_fast_math -gencode arch=compute_120a,code=sm_120a \
        -Iinclude -I"${CUDA_INSTALL_PATH:-/usr/local/cuda-13.2}/include/cccl" \
        -shared -Xcompiler=-fPIC -Xptxas=-v joint.cu -o "$arm.so"
done
