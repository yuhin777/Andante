#!/usr/bin/env bash
# Run the archived shared-load probe on one modeled SM.
set -eo pipefail
sim=$(realpath "${1:?simulator checkout}")
preset=$(realpath "${2:?preset}")
binary=$(realpath "${3:?bw0, bw1 or bw2 executable}")
width=${4:?matrix service bytes per cycle, or frozen}
loops=${5:?loop count}
load_mode=${7:-matrix-only}
case "$load_mode" in
    matrix-only|preset-loads) ;;
    *) echo "Expected matrix-only or preset-loads as the seventh argument." >&2; exit 2 ;;
esac
mkdir "${6:?fresh output directory}"
out=$(realpath "$6")
export CUDA_INSTALL_PATH=${CUDA_INSTALL_PATH:-/usr/local/cuda-13.2}
export PATH="$CUDA_INSTALL_PATH/bin:$PATH" OMP_NUM_THREADS=1
unset ANDANTE_GROUPS ANDANTE_PRODUCER
cd "$sim"
source setup_environment
cd "$out"
cp "$preset"/{gpgpusim.config,config_ampere_islip.icnt,sass_primary_hints.rules} .
sed -i -e 's/^-gpgpu_n_clusters 84$/-gpgpu_n_clusters 1/' \
       -e 's/^-gpgpu_ptx_reorder 1$/-gpgpu_ptx_reorder 0/' \
       -e 's/^-gpgpu_ptx_reorder_sass_guided 1$/-gpgpu_ptx_reorder_sass_guided 0/' \
       -e '/^-ptx_opcode_.*_mxf4 /d' gpgpusim.config
grep -Fxq -- '-gpgpu_shmem_bytes_per_cycle 63' gpgpusim.config
grep -Fxq -- '-gpgpu_n_clusters 1' gpgpusim.config
grep -Fxq -- '-gpgpu_ptx_reorder 0' gpgpusim.config
grep -Fxq -- '-gpgpu_ptx_reorder_sass_guided 0' gpgpusim.config
# The archived matrix-only comparison predates ordinary-load overlap.
if [[ $load_mode == matrix-only ]]; then
    sed -i -e '/^-gpgpu_smem_\(scalar\|v4\)_word_latency /d' -e '/^-gpgpu_shmem_scalar_load_bytes_per_cycle /d' gpgpusim.config
fi
if [[ $width == frozen ]]; then
    sed -i '/^-gpgpu_shmem_ldmatrix_bytes_per_cycle /d' gpgpusim.config
else
    sed -i "s/^-gpgpu_shmem_ldmatrix_bytes_per_cycle .*/-gpgpu_shmem_ldmatrix_bytes_per_cycle $width/" gpgpusim.config
    grep -Fxq -- "-gpgpu_shmem_ldmatrix_bytes_per_cycle $width" gpgpusim.config
fi
ldd "$binary" >runtime.txt
runtime=$(awk '/libcudart.so.* => /{print $3}' runtime.txt)
[[ $runtime == "$sim/lib/"* ]]
sha256sum "$binary" "$runtime" gpgpusim.config >identity.txt
"$binary" 0 "$loops" >simulation.log 2>&1
grep -E '^gpu_sim_cycle =|^access=|^PASS 3072 output lanes' simulation.log
