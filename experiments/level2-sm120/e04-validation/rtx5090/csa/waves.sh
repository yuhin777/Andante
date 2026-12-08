#!/usr/bin/env bash
# Cross the 170-CTA boundary with the registered held-out attention inputs.
set -eo pipefail
build=$(realpath "${1:?RTX 5090 CSA build}")
app=$(realpath "${2:?attention_sim executable}")
cap=$(realpath "${3:?seed-642807 directory}")
out=$(realpath -m "${4:?new output directory}")
here=$(cd "$(dirname "$0")" && pwd)
mkdir "$out"
cuda=${CUDA_INSTALL_PATH:-/usr/local/cuda-13.2}
g++ -std=c++17 -O2 -shared -fPIC -DFLASH_GPGPU_SIM -DFLASH_GPGPU_SIM_OMP \
    -I"$build/simulator/src" -I"$cuda/include" "$here/../rtx5090-joint/kernel-boundaries.cc" \
    -ldl -o "$out/observer.so"
echo "4b39e7d8cf1c331ca2833d66dc346a35784eeb48e3c1783079791615bbd71c5e  $cap/manifest.json" | sha256sum -c -
python3 - "$cap" <<'PY'
import hashlib, json, sys
from pathlib import Path

cap = Path(sys.argv[1])
for key, entry in json.loads((cap / "manifest.json").read_text())["tensors"].items():
    data = (cap / (key + ".bin")).read_bytes()
    if len(data) != entry["bytes"] or hashlib.sha256(data).hexdigest() != entry["sha256"]:
        raise ValueError(key)
PY
cd "$build/simulator"
source setup_environment > "$out/environment.log"
sha256sum -c "$build/runtime.sha256" "$build/runtime-tools.sha256"
ldd "$app" > "$out/ldd.txt"
lib=$(awk '$1=="libcudart.so.13" {print $3}' "$out/ldd.txt")
test "$(realpath "$lib")" = "$(realpath "$build/simulator/lib/$GPGPUSIM_CONFIG/libcudart.so")"
export OMP_NUM_THREADS=${CSA_THREADS:-4}
run_wave() (
    set -e
    n=$1
    dir="$out/q$n"
    cp -R "$build/sparse-5090" "$dir"
    cd "$dir"
    sha256sum "$lib" "$app" "$cap/manifest.json" "$out/observer.so" *.config *.icnt *.rules >identity.sha256
    rc=0
    LD_PRELOAD="$out/observer.so" "$app" "$cap" "$n" >simulation.log 2>&1 || rc=$?
    echo "$rc" >simulation.exit
    if (( rc )); then exit "$rc"; fi
    python3 "$here/../rtx5090-joint/score-release-q1.py" "$dir" \
        "$cap/ref-q$n/bf16.bin" "$cap/ref-q$n/lse.bin" --queries "$n" \
        --manifest "$cap/manifest.json" --shared-word-service >score.json
)
if [[ ${CSA_PARALLEL_WAVES:-0} == 1 ]]; then
    run_wave 84 &
    a=$!
    run_wave 86 &
    b=$!
    rc=0
    wait "$a" || rc=$?
    wait "$b" || rc=$?
    exit "$rc"
fi
run_wave 84
run_wave 86
