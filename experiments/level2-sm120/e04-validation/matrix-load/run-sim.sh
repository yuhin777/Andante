#!/usr/bin/env bash
# Run one ACCESS=2 kernel with one modeled SM and the chosen shared service budget.
set -eo pipefail
sim=$(realpath "${1:?pass the simulator checkout}")
preset=$(realpath "${2:?pass model/rtx5080}")
binary=$(realpath "${3:?pass the shared-cudart benchmark executable}")
budget=${4:?pass a byte budget}
loops=${5:?pass the loop count}
mkdir "${6:?pass a fresh output directory}"
output=$(realpath "$6")
export CUDA_INSTALL_PATH=${CUDA_INSTALL_PATH:-/usr/local/cuda-13.2}
export OMP_NUM_THREADS=1
unset ANDANTE_GROUPS ANDANTE_PRODUCER
cd "$sim"
source setup_environment
cd "$output"
cp "$preset"/{gpgpusim.config,config_ampere_islip.icnt,sass_primary_hints.rules} .
# Reproduce the pre-correction controls across the three pinned builds.
sed -i -e 's/^-gpgpu_n_clusters 84$/-gpgpu_n_clusters 1/' \
       -e 's/^-gpgpu_ptx_reorder 1$/-gpgpu_ptx_reorder 0/' \
       -e 's/^-gpgpu_ptx_reorder_sass_guided 1$/-gpgpu_ptx_reorder_sass_guided 0/' \
       -e "s/^-gpgpu_shmem_bytes_per_cycle 63$/-gpgpu_shmem_bytes_per_cycle $budget/" \
       -e '/^-gpgpu_smem_\(scalar\|v4\)_word_latency /d' -e '/^-gpgpu_shmem_scalar_load_bytes_per_cycle /d' \
       -e '/^-gpgpu_shmem_ldmatrix_bytes_per_cycle /d' \
       -e '/^-ptx_opcode_.*_mxf4 /d' gpgpusim.config
grep -Fxq -- '-gpgpu_n_clusters 1' gpgpusim.config
grep -Fxq -- "-gpgpu_shmem_bytes_per_cycle $budget" gpgpusim.config
grep -Fxq -- '-gpgpu_ptx_reorder 0' gpgpusim.config
grep -Fxq -- '-gpgpu_ptx_reorder_sass_guided 0' gpgpusim.config
ldd "$binary" > runtime.txt
runtime=$(awk '/libcudart.so.* => /{print $3}' runtime.txt)
[[ $runtime == "$sim/lib/"* ]]
{
    hostname
    date -u +'%Y-%m-%dT%H:%M:%SZ'
    git -C "$sim" rev-parse HEAD
    sha256sum "$binary" "$runtime" gpgpusim.config
} > identity.txt
"$binary" 0 "$loops" > simulation.log 2>&1
grep -Fxq 'PASS 3072 output lanes and all 4 packed components' simulation.log
grep -E '^gpu_sim_cycle =|^access=|^PASS' simulation.log
