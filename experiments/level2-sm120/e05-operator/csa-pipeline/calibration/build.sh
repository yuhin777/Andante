#!/usr/bin/env bash
# Run from csa-pipeline. The packed and calibration builds share the same flags.
set -euo pipefail
: "${FI:?Set FI to the pinned FlashInfer checkout}"
echo "6b00b65da4fc6f97dfd41c0a8d677ebb3d36202f9c6a2f78c410c351fc17931b  $FI/include/flashinfer/attention/sparse_mla_sm120/kernels/fp8_prefill/prefill_mg.cuh" | sha256sum -c -
cuda=${CUDA_INSTALL_PATH:-/usr/local/cuda-13.2}
"$cuda/bin/nvcc" --version
make -B FI="$FI" NVCC="$cuda/bin/nvcc -Xcompiler=-fPIC" packed_attention.o
"$cuda/bin/nvcc" "-DCSA_KEY_TILES=${CSA_KEY_TILES:-8}" -O3 -std=c++17 -lineinfo --cudart shared -Xcompiler=-fPIC \
  -gencode 'arch=compute_120a,code=[compute_120a,sm_120a]' --shared \
  calibration/bridge.cu packed_attention.o -o calibration/control.so
python3 - <<'PY'
import ctypes
lib = ctypes.CDLL("./calibration/control.so")
for fn in ("open", "prepare", "select", "map", "attend", "close"):
    getattr(lib, fn + "_control")
PY
