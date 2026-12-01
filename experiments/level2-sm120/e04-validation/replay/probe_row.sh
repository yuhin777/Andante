#!/usr/bin/env bash
set -eo pipefail
src=$(cd "$(dirname "$0")" && pwd)
sim=$(realpath "${1:?simulator checkout}")
preset=$(realpath "${2:?preset}")
bin=$(realpath "${3:?full replay build}")
capture=$(realpath "${4:?capture}")
mkdir "${5:?fresh output directory}"
out=$(realpath "$5")
python3 "$src/verify_capture.py" "$capture" >"$out/capture-check.json"
cp "$preset/"* "$out/"
export CUDA_INSTALL_PATH=${CUDA_INSTALL_PATH:-/usr/local/cuda-13.2}
export PATH="$CUDA_INSTALL_PATH/bin:$PATH" OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
nvcc -std=c++17 -O3 -arch=sm_120a -cudart shared "$src/attention_row.cu" "$bin/attention.o" \
    -Xlinker --wrap=cudaLaunchKernel -o "$out/attention_row"
cd "$sim"
source setup_environment
cd "$out"
ulimit -c 0
ldd ./attention_row >runtime.txt
grep -F "$sim/lib/" runtime.txt | grep -F 'libcudart.so' >/dev/null
rc=0
stdbuf -oL -eL ./attention_row "$capture" >simulation.log 2>&1 || rc=$?
echo "$rc" > simulation.exit
exit "$rc"
