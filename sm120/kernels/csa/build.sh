#!/usr/bin/env bash
# Build resident SM120 objects without a capture, simulator or GPU.
set -euo pipefail
if [[ $# -lt 2 || $# -gt 3 ]]; then
    echo "Usage: $0 FLASHINFER_SOURCE OUTPUT_DIR [all|index|attention]" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
fi=$(realpath "$1")
out=$(realpath -m "$2")
mode=${3:-all}
case "$mode" in all|index|attention) ;; *) echo "Unexpected target $mode" >&2; exit 2 ;; esac
cuda=${CUDA_INSTALL_PATH:-/usr/local/cuda-13.2}
(cd "$fi" && sha256sum -c "$here/flashinfer-headers.sha256")
mkdir -p "$out"
flags=(-std=c++17 -O3 --expt-relaxed-constexpr
       -gencode arch=compute_120a,code=sm_120a -gencode arch=compute_120a,code=compute_120a
       -I"$fi/include" -I"$fi/3rdparty/cutlass/include" -I"$fi/3rdparty/cccl/cub"
       -I"$fi/3rdparty/cccl/libcudacxx/include" -I"$fi/flashinfer/experimental/sm120_dsa_indexer/csrc")
if [[ $mode != attention ]]; then
    # Keep the device symbol namespace stable across absolute checkout paths.
    "$cuda/bin/nvcc" "${flags[@]}" -Xptxas=-uumn -Xcudafe=--orig_src_path_name,index.cu -c "$here/index.cu" -o "$out/index.o"
fi
if [[ $mode != index ]]; then
    # A registered build can pin the filename used for file-local CUDA symbols.
    logical_name=${CSA_ATTENTION_SOURCE_NAME:-attention.cu}
    "$cuda/bin/nvcc" "${flags[@]}" --use_fast_math -Xptxas=-v \
        -Xcudafe="--orig_src_path_name,$logical_name" -c "$here/attention.cu" -o "$out/attention.o"
fi
