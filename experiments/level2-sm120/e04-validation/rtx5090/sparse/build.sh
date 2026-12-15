#!/usr/bin/env bash
# Build the three sparse prefix launchers with one production kernel object.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
kernels=$(cd "$src/../../../../../sm120/kernels/csa" && pwd)
cuda=${CUDA_INSTALL_PATH:-/usr/local/cuda-13.2}
if [[ ${1:-} == --object && $# == 3 ]]; then
    object=$(realpath "$2")
    out=$(realpath -m "$3")
    expected=$(awk '$2=="attention.o" {print $1}' "$src/registered.sha256")
    echo "$expected  $object" | sha256sum -c -
    mkdir "$out"
    cp "$object" "$out/attention.o"
elif [[ $# == 2 ]]; then
    fi=$(realpath "$1")
    out=$(realpath -m "$2")
    mkdir "$out"
    # cudafe uses this logical filename to name file-local symbols in PTX and CUBIN.
    # nvcc still reads the source from this checkout.
    logical_name=/home/lyx/work/e4-kernel-loads-2k49II/replay/attention.cu
    CSA_ATTENTION_SOURCE_NAME="$logical_name" "$kernels/build.sh" "$fi" "$out" attention
else
    echo "Usage: $0 FLASHINFER_SOURCE NEW_DIRECTORY | --object REGISTERED_ATTENTION_O NEW_DIRECTORY" >&2
    exit 2
fi
flags=(-std=c++17 -O3 -arch=sm_120a -cudart shared)
link=("$out/attention.o" -Xlinker --wrap=cudaLaunchKernel)
"$cuda/bin/nvcc" "${flags[@]}" "$src/attention_row.cu" "${link[@]}" -o "$out/attention_sim"
"$cuda/bin/nvcc" "${flags[@]}" -D__real_cudaLaunchKernel=measure_cudaLaunchKernel \
    -c "$src/attention_row.cu" -o "$out/row.o"
"$cuda/bin/nvcc" "${flags[@]}" "$src/time_row.cu" "$out/row.o" "${link[@]}" -o "$out/attention_native"
"$cuda/bin/nvcc" "${flags[@]}" -DANDANTE_CAPTURE_NATIVE_REFERENCE \
    "$src/attention_row.cu" "${link[@]}" -o "$out/attention_reference"
(cd "$out" && sha256sum attention.o attention_sim attention_native attention_reference > launchers.sha256)
bash "$src/verify-images.sh" "$out"/{attention.o,attention_sim,attention_native,attention_reference} > "$out/device-images.txt"
