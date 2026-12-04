#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
: "${FLASHINFER_SRC:?Set FLASHINFER_SRC to the pinned FlashInfer checkout}"
: "${CUDA_HOME:?Set CUDA_HOME to the CUDA 13.2 toolkit}"
build=${1:-"$here/build"}
mkdir -p "$build"
cp "$FLASHINFER_SRC/flashinfer/experimental/sm120_dsa_indexer/csrc/sm120_dsa_indexer.cuh" "$build/"
(
  cd "$build"
  echo '94d4f8eaffed51dd165b0c9dcc1f62c5e565691d673974ac982408deca752361  sm120_dsa_indexer.cuh' | sha256sum -c -
  patch -p1 < "$here/scoring.patch"
)
"$CUDA_HOME/bin/nvcc" -std=c++17 -O3 -gencode=arch=compute_120a,code=sm_120a -Xptxas=-uumn,-v -Xcompiler=-fPIC \
  --shared "$here/launch.cu" -I"$build" -L"$CUDA_HOME/lib64/stubs" -lcuda -o "$build/scoring.so"
