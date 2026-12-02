#!/usr/bin/env bash
# Replay the original 128-query workload with the rebuilt shared model.
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd)
sim=$(realpath "${1:?pass the patched FlashGPU-Sim checkout}")
fixture=$(realpath "${2:?pass the predecessor fixture directory}")
(cd "$fixture" && sha256sum -c "$here/fixture.sha256")
mkdir "${3:?pass a new run directory}"
out=$(realpath "$3")
cp "$here/../../../../model/rtx5080/"* "$out/"
# The reference cycle counts were collected with serial dispatch and grants.
sed -i -e '/^-gpgpu_smem_\(scalar\|v4\)_word_latency /d' -e '/^-gpgpu_shmem_scalar_load_bytes_per_cycle /d' -e '/^-gpgpu_shmem_ldmatrix_bytes_per_cycle /d' "$out/gpgpusim.config"
export CUDA_INSTALL_PATH=${CUDA_INSTALL_PATH:-/usr/local/cuda-13.2}
export PATH="$CUDA_INSTALL_PATH/bin:$PATH" OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
unset ANDANTE_GROUPS ANDANTE_PRODUCER
cd "$sim"
source setup_environment
cd "$out"
ldd "$fixture/baseline" >runtime.txt
awk -v prefix="$sim/lib/" '
    $1 ~ /^libcuda(rt)?\.so/ { seen++; if (index($3, prefix) != 1) wrong = 1 }
    END { exit (!seen || wrong) }
' runtime.txt
ulimit -c 0
status=0
stdbuf -oL -eL "$fixture/baseline" "$fixture/index" "$fixture/attention" \
    "$fixture/modules" 11000 3000 >simulation.log 2>&1 || status=$?
echo "$status" >simulation.exit
if ((status)); then tail -20 simulation.log >&2; exit "$status"; fi
bash "$here/check.sh" "$out"
