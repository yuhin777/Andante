#!/usr/bin/env bash
# Run the identical shared-cudart executable on one modeled SM.
set -eo pipefail
sim=$(realpath "${1:?simulator checkout}")
preset=$(realpath "${2:?preset directory}")
bin=$(realpath "${3:?chase executable}")
mkdir "${4:?fresh output directory}"
out=$(realpath "$4")
latency=${5:-29}
export CUDA_INSTALL_PATH=${CUDA_INSTALL_PATH:-/usr/local/cuda-13.2}
export PATH="$CUDA_INSTALL_PATH/bin:$PATH" OMP_NUM_THREADS=1
cd "$sim"
source setup_environment
ldd "$bin" > "$out/runtime.txt"
runtime=$(awk '/libcudart.so.* => /{print $3}' "$out/runtime.txt")
[[ "$runtime" == "$sim/lib/"* ]]
cp "$preset"/{gpgpusim.config,config_ampere_islip.icnt,sass_primary_hints.rules} "$out"
cd "$out"
sed -i -e 's/^-gpgpu_n_clusters 84$/-gpgpu_n_clusters 1/' \
       -e "s/^-gpgpu_smem_latency 29$/-gpgpu_smem_latency $latency/" \
       -e '/^-ptx_opcode_.*_mxf4 /d' gpgpusim.config
grep -Fxq -- '-gpgpu_n_clusters 1' gpgpusim.config
grep -Fxq -- "-gpgpu_smem_latency $latency" gpgpusim.config
sha256sum "$bin" "$runtime" gpgpusim.config > sha256.txt
for words in 1 4; do
    for groups in 2 6 10; do
        log="w$words-g$groups.log"
        "$bin" "$words" "$groups" 1 > "$log" 2>&1
        grep -E '^PASS |^gpu_sim_cycle =|^gpu_tot_issued_cta =' "$log"
    done
done
