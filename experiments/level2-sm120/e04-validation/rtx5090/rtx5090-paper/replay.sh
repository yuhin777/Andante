#!/usr/bin/env bash
# Replay one original paper capture, with inputs/data and inputs/launchers as released.
set -eo pipefail
sim=$(realpath "${1:?simulator checkout}")
preset=$(realpath "${2:?preset directory}")
inputs=$(realpath "${3:?capture directory}")
out=$(realpath -m "${4:?new output directory}")
case "$(basename "$inputs")" in
    m1760_n16_k1760) elements=28160; ctas=28 ;;
    m3072_n16_k1024) elements=49152; ctas=48 ;;
    m2048_n128_k2048) elements=262144; ctas=64 ;;
    *) echo "Unknown paper capture directory" >&2; exit 2 ;;
esac
export CUDA_INSTALL_PATH=${CUDA_INSTALL_PATH:-/usr/local/cuda-13.2}
export PATH="$CUDA_INSTALL_PATH/bin:$PATH"
export OMP_NUM_THREADS=1
cd "$sim"
source setup_environment >/dev/null
mkdir "$out"
cd "$out"
cp "$preset"/{gpgpusim.config,config_ampere_islip.icnt,sass_primary_hints.rules} .
exe=$inputs/launchers/kernel_tma_gemm_launch1
ldd "$exe" > runtime.txt
lib=$(awk '$1=="libcudart.so.12"{print $3}' runtime.txt)
[[ "$lib" == "$sim/lib/"* ]]
sha256sum "$lib" "$exe" "$inputs"/launchers/kernel_tma_gemm_launch1_kernel.{fatbin,ptx,cubin} "$inputs"/data/*.bin {gpgpusim.config,config_ampere_islip.icnt,sass_primary_hints.rules} > identity.sha256
/usr/bin/time -f %e -o wall.txt timeout -k 3s 597s "$exe" > simulation.log 2>&1
grep -qx 'kernel_name = kernel_tma_gemm *' simulation.log
grep -qx "gpu_tot_issued_cta = $ctas" simulation.log
grep -Fx "  Validation PASSED for arg[2]: all $elements elements match" simulation.log
grep -E '^gpu_(tot_sim_cycle|kernel_sim_cycle\[1\]|tot_issued_cta) = ' simulation.log
