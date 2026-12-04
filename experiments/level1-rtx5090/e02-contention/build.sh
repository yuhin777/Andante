#!/usr/bin/env bash
set -euo pipefail
fi=${1:?Pinned FlashInfer source root required}
cd "$(dirname "$0")"
cuda=${CUDA_HOME:-/usr/local/cuda-13.2}
if [[ ! -d "$cuda/bin" && -d /usr/local/cuda/bin ]]; then
  cuda=/usr/local/cuda
fi
nvcc=$([[ -x "$cuda/bin/nvcc" ]] && echo "$cuda/bin/nvcc" || echo nvcc)
ix="$fi/flashinfer/experimental/sm120_dsa_indexer/csrc"
at="$fi/include/flashinfer/attention/sparse_mla_sm120/kernels/fp8_prefill"
sha256sum -c <<CHECKSUMS
94d4f8eaffed51dd165b0c9dcc1f62c5e565691d673974ac982408deca752361  $ix/sm120_dsa_indexer.cuh
6b00b65da4fc6f97dfd41c0a8d677ebb3d36202f9c6a2f78c410c351fc17931b  $at/prefill_mg.cuh
CHECKSUMS
mkdir -p build/traced
flags=(-O3 -std=c++17 -gencode arch=compute_120a,code=sm_120a -Xcompiler=-fPIC -shared --expt-relaxed-constexpr
       -I"$ix" -I"$at" -I"$fi/include" -I"$fi/3rdparty/cutlass/include"
       -I"$fi/3rdparty/cccl/cub" -I"$fi/3rdparty/cccl/libcudacxx/include" -L"$cuda/lib64/stubs")
python3 - "$ix" "$at" <<'PY'
from pathlib import Path
import sys
for root, name, marker, call in [
    (sys.argv[1], "sm120_dsa_indexer.cuh", "  // EXACT runs its phases in one cooperative launch.", "  Scope timing_scope(index_trace);\n"),
    (sys.argv[2], "prefill_mg.cuh", "  prefill_mg_impl<MT, QkMode, NUM_HEADS, PAGE_BLOCK_SIZE, /*DUAL_CACHE=*/true,", "  Scope timing_scope(attn_trace);\n"),
]:
    text = (Path(root) / name).read_text()
    assert text.count(marker) == 1
    Path("build/traced", name).write_text(text.replace(marker, call + marker))
PY
"$nvcc" "${flags[@]}" production.cu -lcuda -o build/production.so &
native=$!
"$nvcc" -Ibuild/traced -include trace.h -DTRACE "${flags[@]}" production.cu -lcuda -o build/trace.so &
traced=$!
"$nvcc" -std=c++17 -O3 -gencode arch=compute_120a,code=sm_120a -Xcompiler=-fPIC -shared stress.cu -o build/stress.so
wait "$native"
wait "$traced"
