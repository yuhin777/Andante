#!/usr/bin/env bash
# Replay the existing first-query binary with its original launch and data.
set -eo pipefail
sim=$(realpath "${1:?built simulator}")
preset=$(realpath "${2:?preset directory}")
binary=$(realpath "${3:?attention_row executable}")
capture=$(realpath "${4:?capture directory}")
guide=${5:?guide on or off}
mkdir "${6:?fresh output directory}"
out=$(realpath "$6")
verifier=${VERIFY_CAPTURE:-$(dirname "$0")/../../replay/verify_capture.py}
python3 "$verifier" "$capture" > "$out/capture-check.json"
cp "$preset"/{gpgpusim.config,config_ampere_islip.icnt,sass_primary_hints.rules} "$out/"
cd "$out"
grep -Fxq -- '-gpgpu_ptx_reorder 1' gpgpusim.config
grep -Fxq -- '-gpgpu_ptx_reorder_sass_guided 1' gpgpusim.config
case "$guide" in
    on) ;;
    off) sed -i 's/^-gpgpu_ptx_reorder_sass_guided 1$/-gpgpu_ptx_reorder_sass_guided 0/' gpgpusim.config ;;
    *) exit 2 ;;
esac
export CUDA_INSTALL_PATH=${CUDA_INSTALL_PATH:-/usr/local/cuda-13.2}
export PATH="$CUDA_INSTALL_PATH/bin:$PATH" OMP_NUM_THREADS=1
cd "$sim"
source setup_environment
cd "$out"
ulimit -c 0
ldd "$binary" > runtime.txt
runtime=$(awk '/libcudart.so.* => /{print $3}' runtime.txt)
[[ $runtime == "$sim/lib/"* ]]
sha256sum "$binary" "$runtime" gpgpusim.config config_ampere_islip.icnt sass_primary_hints.rules > identity.sha256
rc=0
stdbuf -oL -eL "$binary" "$capture" >simulation.log 2>&1 || rc=$?
echo "$rc" >simulation.exit
[[ $rc == 0 ]] || exit "$rc"
grep -Fxq 'PASS all 64 heads of the first query' simulation.log
