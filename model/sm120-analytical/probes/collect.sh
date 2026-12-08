#!/usr/bin/env bash
# Collect standalone RTX 5090 calibration and development probes in a new directory.
set -euo pipefail
if [[ $# != 1 || -z $1 || $1 == -* ]]; then
    echo "usage: $0 NEW_RUN_DIRECTORY" >&2
    exit 2
fi
src=$(cd -- "$(dirname -- "$0")" && pwd -P)
for tool in nvcc cuobjdump nvidia-smi sha256sum gzip; do
    command -v "$tool" >/dev/null || { echo "Missing $tool" >&2; exit 2; }
done
compiler=$(nvcc --version)
if [[ $compiler != *"release 12.8,"* ]]; then
    echo "Select CUDA 12.8 on PATH before activating the Python probe environment." >&2
    exit 2
fi
revision=${ANDANTE_REVISION:-$(git -C "$src" rev-parse HEAD)}
mkdir -- "$1"
out=$(cd -- "$1" && pwd -P)
{
    printf 'revision=%s\ncommand=' "$revision"
    printf '%q ' "$0" "$@"
    printf '\nCUDA_VISIBLE_DEVICES=%s\n' "${CUDA_VISIBLE_DEVICES-unset}"
    date -u
    printf '%s\n' "$compiler"
    cuobjdump --version
    nvidia-smi -q
} > "$out/environment.txt"

# Preserve the original independent manifest and validation log format.
bash "$src/run.sh" "$out/cal01"
(cd "$out/cal01" && sha256sum -c SHA256SUMS)

probe() (
    local dir=$1 stem=$2 arch=${3:-sm_120} csv=${4:-probe.csv} log=${5:-check.log}
    mkdir "$out/$dir"
    cd "$out/$dir"
    cp "$src/$stem.cu" .
    nvcc -O3 -std=c++17 -arch="$arch" -Xptxas=-v "$stem.cu" -o "$stem" 2>build.log
    cuobjdump -sass "$stem" | gzip -n > "$stem.sass.gz"
    "./$stem" > "$csv" 2> "$log"
    grep -q '^PASS ' "$log"
    sha256sum "$stem.cu" "$stem" "$stem.sass.gz" build.log "$csv" "$log" > SHA256SUMS
    sha256sum -c SHA256SUMS
)
probe latency01 latency
probe dep01 dependency
probe sync01 sync_grid
probe branch01 branch
probe dispatch01 dispatch
probe ctrl01 controls sm_120 controls.csv controls.log
probe mix01 overlap sm_120a mix.csv
probe vector01 vector
probe hist01 histogram

probe burst01 burst
