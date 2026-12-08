#!/usr/bin/env bash
# Replay the historical integrated model at the single-row and wave-boundary sizes.
set -eo pipefail
if [[ $# -lt 4 || $# -gt 5 ]]; then
    echo "Usage: $0 SIMULATOR CAPTURE ATTENTION_SIM NEW_OUTPUT_DIRECTORY [PRESET_DIRECTORY]" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
historical=$(realpath "${HISTORICAL:?path to the historical integrated Andante checkout}")
revision=34be0b5854ea9bbf6e7a96da67d9b93f0d2f6ef3
test "$(git -C "$historical" rev-parse HEAD)" = "$revision"
git -C "$historical" diff --exit-code "$revision" -- model/flashgpu-sm120.patch
model="$historical/model"
preset=$(realpath "${5:-$here/../../../../../tools/flashgpu-sim/rtx5090}")
sim=$(realpath "$1")
capture=$(realpath "$2")
app=$(realpath "$3")
out=$(realpath -m "$4")
mkdir "$out"

# Use the same source identity check as the original prefix predictions.
bash "$here/verify-source.sh" "$model/flashgpu-sm120.patch" "$sim" > "$out/source.txt"
unset ANDANTE_PRODUCER ANDANTE_GROUPS E4_GCC_LAUNCH PHASE_TRACE
cd "$sim"
source setup_environment
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-4}
cd "$out"
ldd "$app" > runtime.txt
runtime=$(awk '$1 == "libcudart.so.13" {print $3}' runtime.txt)
[[ "$runtime" == "$sim/lib/"* ]] || { echo "Expected the FlashGPU-Sim runtime" >&2; exit 1; }
sha256sum "$capture/manifest.json" | cut -d' ' -f1 > capture.sha256
files=(gpgpusim.config config_ampere_islip.icnt sass_primary_hints.rules)
sha256sum "$runtime" "$app" "$capture/manifest.json" > identities.txt
for rows in 1 85 86; do
    mkdir "q$rows"
    cd "q$rows"
    for file in "${files[@]}"; do
        cp -L "$preset/$file" .
    done
    sha256sum "${files[@]}" > preset.sha256
    budget=2100
    if [[ $rows == 1 ]]; then budget=600; fi
    /usr/bin/time -f '%e' -o wall-seconds.txt timeout -k 5 "$((budget - 5))" "$app" "$capture" "$rows" > simulation.log 2>&1
    grep -E '^gpu_kernel_sim_cycle|^gpu_tot_issued_cta|^First .*BF16 elements|^PASS all 64 heads' simulation.log > result.txt
    grep -qx "gpu_tot_issued_cta = $((2 * rows))" result.txt
    grep -q '^PASS all 64 heads' result.txt
    sha256sum bf16.bin lse.bin > outputs.sha256
    cd "$out"
done
