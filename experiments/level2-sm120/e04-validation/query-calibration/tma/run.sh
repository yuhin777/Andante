#!/usr/bin/env bash
# Build once and run that executable in both environments.
set -eo pipefail
action=${1:?build, native or sim}
work=$(realpath "${2:?working directory}")
here=$(cd "$(dirname "$0")" && pwd)
export CUDA_INSTALL_PATH=${CUDA_INSTALL_PATH:-/usr/local/cuda-13.2}
export PATH="$CUDA_INSTALL_PATH/bin:$PATH"
cd "$work"
case "$action" in
    build)
        nvcc -std=c++17 -O3 -cudart shared -gencode arch=compute_120a,code=sm_120a \
            -gencode arch=compute_120a,code=compute_120a "$here/mix.cu" -o mix
        cuobjdump --dump-ptx mix > ptx.txt
        cuobjdump --dump-sass mix > sass.txt
        nvcc --version > compiler.txt
        sha256sum mix "$here/mix.cu" > build.sha256
        ;;
    native)
        mkdir native
        cd native
        export LD_LIBRARY_PATH="$CUDA_INSTALL_PATH/lib64:/usr/lib/wsl/lib"
        ldd ../mix > runtime.txt
        grep 'libcudart' runtime.txt | grep -F "$CUDA_INSTALL_PATH/lib64/"
        sha256sum ../mix > binary.sha256
        nvidia-smi --query-gpu=name,uuid,driver_version --format=csv > gpu.csv
        nvidia-smi --query-gpu=timestamp,clocks.current.sm,clocks.current.memory,pstate,utilization.gpu \
            --format=csv -lms 100 > clocks.csv &
        monitor=$!
        trap 'kill "$monitor" 2>/dev/null || true' EXIT
        for n in 7 15; do
            ../mix "$n" 8 16 > "$n.log"
        done
        ;;
    sim)
        sim=$(realpath "${3:?simulator checkout}")
        result=${5:-sim}
        counts=(7 15)
        if [[ $result != sim ]]; then counts=(15); fi
        preset=$(realpath "${4:?5080 preset}")
        export OMP_NUM_THREADS=1
        cd "$sim"
        source setup_environment
        cd "$work"
        mkdir "$result"
        cd "$result"
        ldd ../mix > runtime.txt
        grep 'libcudart' runtime.txt | grep -F "$sim/lib/"
        sha256sum ../mix "$(awk '/libcudart/ {print $3}' runtime.txt)" > binary.sha256
        cp "$preset"/{gpgpusim.config,config_ampere_islip.icnt,sass_primary_hints.rules} .
        sed -i -e 's/^-gpgpu_n_clusters 84$/-gpgpu_n_clusters 1/' \
            -e '/^-ptx_opcode_.*_mxf4 /d' gpgpusim.config
        if [[ $result != *guide ]]; then
            sed -i -e 's/^-gpgpu_ptx_reorder 1$/-gpgpu_ptx_reorder 0/' \
                -e 's/^-gpgpu_ptx_reorder_sass_guided 1$/-gpgpu_ptx_reorder_sass_guided 0/' gpgpusim.config
        fi
        grep -Fxq -- '-gpgpu_n_clusters 1' gpgpusim.config
        for n in "${counts[@]}"; do
            ../mix "$n" 8 1 > "$n.log" 2>&1
            cp gpgpu_inst_stats.txt "$n.stats"
        done
        ;;
    *) exit 2 ;;
esac
