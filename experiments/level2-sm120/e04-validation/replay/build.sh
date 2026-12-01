#!/usr/bin/env bash
# Compile the exact FlashInfer specializations and package each captured Triton image.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
fi=$(realpath "${1:?FlashInfer checkout}")
capture=$(realpath "${2:?capture directory}")
out=$(realpath -m "${3:?output directory}")
mkdir -p "$out"
python3 "$src/verify_capture.py" "$capture" >"$out/capture-check.json"
# The 5080 build uses the 4f3c43cf source tarball. Check the compiled entry headers.
(cd "$fi" && sha256sum -c "$src/flashinfer-headers.sha256")
cuda=${CUDA_INSTALL_PATH:-/usr/local/cuda-13.2}
flags=(-std=c++17 -O3 --expt-relaxed-constexpr
    -gencode arch=compute_120a,code=sm_120a -gencode arch=compute_120a,code=compute_120a
    -I"$fi/include" -I"$fi/3rdparty/cutlass/include"
    -I"$fi/3rdparty/cccl/cub" -I"$fi/3rdparty/cccl/libcudacxx/include"
    -I"$fi/flashinfer/experimental/sm120_dsa_indexer/csrc")
"$cuda/bin/nvcc" "${flags[@]}" --use_fast_math -c "$src/attention.cu" -o "$out/attention.o"
"$cuda/bin/nvcc" "${flags[@]}" -Xptxas=-uumn -c "$src/index.cu" -o "$out/index.o"
"$cuda/bin/nvcc" "${flags[@]}" "$src/pipeline.cu" "$out/attention.o" "$out/index.o" \
    -cudart shared -L"$cuda/lib64/stubs" -lcuda -o "$out/replay"
for name in count_ids map_batch; do
    ptx="$capture/$name.ptx"
    target=$(awk '/^\.target /{print $2; exit}' "$ptx")
    # Keep the exact native image as well as the corresponding simulator PTX.
    "$cuda/bin/fatbinary" --create="$out/$name.fatbin" -64 \
        --image3="kind=elf,sm=${target#sm_},file=$capture/$name.cubin" \
        --image3="kind=ptx,sm=${target#sm_},file=$ptx"
    "$cuda/bin/ptxas" -v -arch="$target" "$ptx" -o /dev/null 2>"$out/$name.ptxinfo"
    cp "$ptx" "$out/$name.ptx"
done

(cd "$capture" && sha256sum count_ids.{ptx,cubin} map_batch.{ptx,cubin}) >"$out/triton-inputs.sha256"
(cd "$out" && sha256sum replay count_ids.fatbin map_batch.fatbin) >"$out/replay-files.sha256"
