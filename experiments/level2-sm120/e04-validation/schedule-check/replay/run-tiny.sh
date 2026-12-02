#!/usr/bin/env bash
# Preserve production scheduling while reducing the independent-load probes to one SM.
set -eo pipefail
sim=$(realpath "${1:?built simulator}")
preset=$(realpath "${2:?preset directory}")
bins=$(realpath "${3:?directory with bw0, bw1 and bw2}")
mkdir "${4:?fresh output directory}"
out=$(realpath "$4")
export CUDA_INSTALL_PATH=${CUDA_INSTALL_PATH:-/usr/local/cuda-13.2}
export PATH="$CUDA_INSTALL_PATH/bin:$PATH" OMP_NUM_THREADS=1
cd "$sim"
source setup_environment
for access in 0 1 2; do
    for loops in 4 16; do
        mkdir "$out/bw$access-$loops"
        cd "$out/bw$access-$loops"
        cp "$preset"/{gpgpusim.config,config_ampere_islip.icnt,sass_primary_hints.rules} .
        sed -i -e 's/^-gpgpu_n_clusters 84$/-gpgpu_n_clusters 1/' \
            -e '/^-ptx_opcode_.*_mxf4 /d' gpgpusim.config
        for setting in '-gpgpu_n_clusters 1' '-gpgpu_ptx_reorder 1' '-gpgpu_ptx_reorder_sass_guided 1'; do
            grep -Fxq -- "$setting" gpgpusim.config
        done
        binary="$bins/bw$access"
        ldd "$binary" > runtime.txt
        runtime=$(awk '/libcudart.so.* => /{print $3}' runtime.txt)
        [[ $runtime == "$sim/lib/"* ]]
        sha256sum "$binary" "$runtime" gpgpusim.config sass_primary_hints.rules > identity.sha256
        "$binary" 0 "$loops" >simulation.log 2>&1
        grep -q '^PASS 3072 output lanes' simulation.log
    done
done
