#!/usr/bin/env bash
# Compile the native resident path and observers against the registered runtime.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
fi=$(realpath "${1:?FlashInfer source at 4f3c43c}")
capture=$(realpath "${2:?capture directory}")
build=$(realpath "${3:?RTX 5090 build}")
object=$(realpath "${4:?registered attention.o}")
out=$(realpath -m "${5:?new output directory}")
mkdir "$out"
cuda=${CUDA_INSTALL_PATH:-/usr/local/cuda-13.2}
echo "c4b96c16049ada76a318a64b6db9db04960d77cb3839c5b55dcccd6751ca73fc  $capture/manifest.json" | sha256sum -c -
python3 "$here/../sparse/verify_capture.py" "$capture" >"$out/capture-check.json"
(cd "$fi" && sha256sum -c "$here/../sparse/flashinfer-headers.sha256")
expected=$(awk '$2=="attention.o" {print $1}' "$here/../sparse/registered.sha256")
echo "$expected  $object" | sha256sum -c -
flags=(-std=c++17 -O3 --expt-relaxed-constexpr
       -gencode arch=compute_120a,code=sm_120a -gencode arch=compute_120a,code=compute_120a
       -I"$fi/include" -I"$fi/3rdparty/cutlass/include" -I"$fi/3rdparty/cccl/cub"
       -I"$fi/3rdparty/cccl/libcudacxx/include" -I"$fi/flashinfer/experimental/sm120_dsa_indexer/csrc")
"$cuda/bin/nvcc" "${flags[@]}" -Xptxas=-uumn -c "$here/index.cu" -o "$out/index.o"
"$cuda/bin/nvcc" "${flags[@]}" "$here/pipeline.cu" "$object" "$out/index.o" \
    -Xlinker --wrap=cudaLaunchKernel -cudart shared -L"$cuda/lib64/stubs" -lcuda -o "$out/replay"
for name in count_ids map_batch; do
    target=$(awk '/^\.target /{print $2; exit}' "$capture/$name.ptx")
    "$cuda/bin/fatbinary" --create="$out/$name.fatbin" -64 \
        --image3="kind=elf,sm=${target#sm_},file=$capture/$name.cubin" \
        --image3="kind=ptx,sm=${target#sm_},file=$capture/$name.ptx"
done
g++ -std=c++17 -O2 -shared -fPIC -DFLASH_GPGPU_SIM -DFLASH_GPGPU_SIM_OMP \
    -I"$build/simulator/src" -I"$cuda/include" "$here/first-qk.cc" "$here/output-ack.cc" \
    "$here/../rtx5090-joint/kernel-boundaries.cc" -ldl -o "$out/observe.so"
(cd "$out" && sha256sum replay index.o *.fatbin observe.so > images.sha256)
