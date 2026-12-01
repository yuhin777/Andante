#!/usr/bin/env bash
# Run one kernel and record the unmodified simulator interval and full numerical check.
set -eo pipefail
src=$(cd "$(dirname "$0")" && pwd)
sim=$(realpath "${1:?simulator checkout}")
preset=$(realpath "${2:?preset}")
binary=$(realpath "${3:?attention_only executable}")
capture=$(realpath "${4:?capture}")
mkdir "${5:?fresh output directory}"
out=$(realpath "$5")
python3 "$src/../replay/verify_capture.py" "$capture" >"$out/capture-check.json"
cp "$preset"/{gpgpusim.config,config_ampere_islip.icnt,sass_primary_hints.rules} "$out/"
export CUDA_INSTALL_PATH=${CUDA_INSTALL_PATH:-/usr/local/cuda-13.2}
export PATH="$CUDA_INSTALL_PATH/bin:$PATH" OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
unset ANDANTE_PRODUCER ANDANTE_GROUPS
cd "$sim"
source setup_environment
cd "$out"
ulimit -c 0
ldd "$binary" >runtime.txt
runtime=$(awk '/libcudart.so.* => /{print $3}' runtime.txt)
[[ $runtime == "$sim/lib/"* ]]
{
    hostname
    git -C "$sim" rev-parse HEAD
    sha256sum "$binary" "$runtime" gpgpusim.config config_ampere_islip.icnt sass_primary_hints.rules
} >identity.txt
rc=0
stdbuf -oL -eL "$binary" "$capture" >simulation.log 2>&1 || rc=$?
echo "$rc" >simulation.exit
[[ $rc == 0 ]] || exit "$rc"
grep -Fxq 'PASS full-grid attention output' simulation.log
grep -E '^Launching real DSv4 kernel:|^gpu_sim_cycle =|^BF16 elements=|^PASS full-grid' simulation.log
