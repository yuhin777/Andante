#!/usr/bin/env bash
# Run the same binary and one-warp cases under a specified simulator and preset.
set -eo pipefail
sim=$(realpath "${1:?simulator checkout}")
preset=$(realpath "${2:?preset directory}")
binary=$(realpath "${3:?bank probe binary}")
mkdir "${4:?fresh result directory}"
output=$(realpath "$4")
export CUDA_INSTALL_PATH=${CUDA_INSTALL_PATH:-/usr/local/cuda-13.2}
export PATH="$CUDA_INSTALL_PATH/bin:$PATH" OMP_NUM_THREADS=1
unset ANDANTE_GROUPS ANDANTE_PRODUCER
cd "$sim"
source setup_environment
cd "$output"
cp "$preset"/{gpgpusim.config,config_ampere_islip.icnt,sass_primary_hints.rules} .
sed -i -e 's/^-gpgpu_n_clusters 84$/-gpgpu_n_clusters 1/' \
       -e 's/^-gpgpu_ptx_reorder 1$/-gpgpu_ptx_reorder 0/' \
       -e 's/^-gpgpu_ptx_reorder_sass_guided 1$/-gpgpu_ptx_reorder_sass_guided 0/' \
       -e '/^-ptx_opcode_.*_mxf4 /d' gpgpusim.config
grep -Fxq -- '-gpgpu_n_clusters 1' gpgpusim.config
runtime=$(ldd "$binary" | awk '/libcudart.so.* => /{print $3}')
[[ $runtime == "$sim/lib/"* ]]
sha256sum "$binary" "$runtime" gpgpusim.config >identity.txt
for case in 'contiguous 1 0xffffffff' 'broadcast 0 0xffffffff' \
            'conflict 32 0xffffffff' 'two_lanes 32 0x80000001' 'empty 32 0'; do
    read -r name stride mask <<< "$case"
    for repeats in 1 9; do
        log="$name-$repeats.log"
        "$binary" "$stride" "$mask" "$repeats" > "$log" 2>&1
        grep -E '^PASS 32 lanes|^gpu_sim_cycle =|^gpgpu_n_shmem_bkconflict =' "$log"
    done
done
