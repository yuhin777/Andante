#!/usr/bin/env bash
set -eo pipefail
mode=${1:?build, native or sim}
if [[ "$mode" == build ]]; then
    src=$(cd "$(dirname "$0")" && pwd)
    out=$(realpath -m "${2:?new output directory}")
    cuda=${CUDA_INSTALL_PATH:-/usr/local/cuda-13.2}
    mkdir "$out"
    "$cuda/bin/nvcc" -std=c++17 -O3 -lineinfo -gencode arch=compute_120a,code=sm_120a \
        -gencode arch=compute_120a,code=compute_120a -cudart shared "$src/probe.cu" -o "$out/probe"
    "$cuda/bin/cuobjdump" --dump-sass "$out/probe" > "$out/image.sass"
    sha256sum "$src/probe.cu" "$out/probe" "$out/image.sass" > "$out/image.sha256"
    exit
fi
app=$(realpath "${2:?probe executable}")
out=$(realpath -m "${3:?new output directory}")
mkdir "$out"
case "$mode" in
  native)
    cuda=$(realpath "${CUDA_HOME:-/usr/local/cuda-13.2}")
    export LD_LIBRARY_PATH="$cuda/lib64:${LD_LIBRARY_PATH:-}"
    samples=22
    device=${CUDA_VISIBLE_DEVICES:-0}
    name=$(nvidia-smi -i "$device" --query-gpu=name --format=csv,noheader)
    if [[ "$name" != "NVIDIA GeForce RTX 5090" ]]; then
        echo "Set CUDA_VISIBLE_DEVICES to one GeForce RTX 5090." >&2
        exit 2
    fi
    uuid=$(nvidia-smi -i "$device" --query-gpu=uuid --format=csv,noheader)
    export CUDA_VISIBLE_DEVICES="$uuid"
    nvidia-smi --list-gpus > "$out/device.txt"
    nvidia-smi -i "$uuid" --query-gpu=name,uuid,driver_version --format=csv >> "$out/device.txt"
    ;;
  sim)
    preset=$(realpath "${PRESET:?RTX 5090 preset directory}")
    sim=$(realpath "${SIM:?patched simulator checkout}")
    cd "$sim"
    unset ANDANTE_GROUPS ANDANTE_PRODUCER E4_GCC_LAUNCH PHASE_TRACE GPGPUSIM_SASS_PTXLINE_GUIDE
    source setup_environment
    export OMP_NUM_THREADS=1
    samples=1
    ;;
  *) exit 2 ;;
esac
lib=$(ldd "$app" | awk '$1=="libcudart.so.13" {print $3}')
lib=$(realpath "$lib")
case "$mode" in
  native) [[ "$lib" == "$cuda/"* ]] ;;
  sim) [[ "$lib" == "$sim/lib/"* ]] ;;
esac
sha256sum "$app" "$lib" > "$out/runtime.sha256"
cd "$out"
if [[ "$mode" == sim ]]; then
    cp -L "$preset"/{gpgpusim.config,config_ampere_islip.icnt,sass_primary_hints.rules} .
    sha256sum gpgpusim.config config_ampere_islip.icnt sass_primary_hints.rules > config.sha256
fi
for w in 1 8; do
    for c in 1 4; do
        for n in 64 192; do
            log="run-$w-$c-$n.log"
            "$app" "$w" "$c" "$n" "$samples" > "$log" 2>&1
            grep '^K64 ' "$log" >> samples.txt
            if [[ "$mode" == sim ]]; then
                awk -v w="$w" -v c="$c" -v n="$n" '/^gpu_kernel_sim_cycle\[[0-9]+\] = / {print w,c,n,$NF; found++} END {exit found!=1}' "$log" >> kernel-cycles.txt
            fi
        done
    done
done
