#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 2 || ( $1 != common && $1 != native ) ]]; then
    cat <<'HELP'
Usage: EXPECTED_UUID=GPU-... bash KIT/run.sh common|native NEW_OUT
Build KIT with ax/stage.py. Use a fresh NEW_OUT for each plan on the same RTX 5090.
Common uses PyTorch 2.10.0+cu128 and Native uses PyTorch 2.11.0+cu130.
Both use Triton 3.6.0. Native needs the pinned FlashInfer build and NVML.
HELP
    [[ $# == 1 && $1 == --help ]]
    exit
fi
: "${EXPECTED_UUID:?Select the physical RTX 5090 by UUID}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True MAX_JOBS="${MAX_JOBS:-4}"
kit=$(cd "$(dirname "$0")" && pwd)
(cd "$kit" && sha256sum -c --quiet inputs.sha256)
mkdir -p "$(dirname "$2")"
mkdir "$2"
nvidia-smi -q > "$2/start.txt"
python3 -m pip freeze > "$2/packages.txt"
python3 "$kit/worker.py" "$1" "$2" identity
if [[ $1 == common ]]; then
    python3 "$kit/worker.py" common "$2" measure
else
    # One context and offset per process so the graph pools never overlap.
    for offset in 200000 300000 400000; do
        for length in 131072 262144; do
            python3 "$kit/worker.py" native "$2" measure "$length" "$offset"
        done
    done
fi
nvidia-smi -q > "$2/end.txt"
(cd "$2" && find . -type f ! -name SHA256SUMS -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS)
