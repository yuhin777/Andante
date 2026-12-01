#!/usr/bin/env bash
# Run in a fresh simulator process. All work in a replay uses stream zero.
set -eo pipefail
src=$(cd "$(dirname "$0")" && pwd)
sim=$(realpath "${1:?simulator checkout}")
preset=$(realpath "${2:?preset directory}")
bin=$(realpath "${3:?replay build directory}")
capture=$(realpath "${4:?native capture directory}")
mode=${5:?full, mapping or metadata}
mkdir "${6:?fresh output directory}"
out=$(realpath "$6")
python3 "$src/verify_capture.py" "$capture" >"$out/capture-check.json"
(cd "$capture" && sha256sum -c "$bin/triton-inputs.sha256") >"$out/modules-check.txt"
(cd "$bin" && sha256sum -c replay-files.sha256) >>"$out/modules-check.txt"
cp "$preset/"* "$out/"
export CUDA_INSTALL_PATH=${CUDA_INSTALL_PATH:-/usr/local/cuda-13.2}
export PATH="$CUDA_INSTALL_PATH/bin:$PATH" OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
unset ANDANTE_GROUPS ANDANTE_PRODUCER
cd "$sim"
source setup_environment
cd "$out"
ulimit -c 0
ldd "$bin/replay" >runtime.txt
grep -F "$sim/lib/" runtime.txt | grep -E 'libcudart?\.so|libcuda\.so' >/dev/null
status=0
stdbuf -oL -eL "$bin/replay" "$capture" "$bin" "$mode" >simulation.log 2>&1 || status=$?
echo "$status" >simulation.exit
exit "$status"
