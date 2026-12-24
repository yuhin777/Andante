#!/usr/bin/env bash
# Single RTX 5090, Python 3.11+, PyTorch 2.10.0+cu128, Triton 3.6.0, NumPy,
# safetensors, C++17 and nvcc with SM120a support. Use the default allocator.
set -euo pipefail
if [[ $# != 2 || $1 == --help ]]; then
    cat <<'HELP'
Usage: bash lite/run.sh INPUT_DIR RAW_DIR
Supply the eight BF16 safetensors and index from fxmeng/DSV2-Lite-DSA-Sparse-1250
at aa6cf560dbf88cac0df3ccfdef6c3a68134308d5 and the pinned tokens.bin.
Build tokens.bin with duckdb 1.4.3, tokenizers 0.22.2 and the checkpoint tokenizer.
    python3 lite/tokens.py INPUT_DIR TEST.parquet TRAIN.parquet
Use test and train from Salesforce/wikitext (wikitext-2-raw-v1) at
b08601e04326c79dfdd32d625aee71d232d685c3. The runner creates lite/out,
lite/validation and extra/validation under RAW_DIR. Use a fresh output directory.
Set EXPECTED_UUID to verify placement against the A.X-K2 runs.
HELP
    [[ $# == 1 && $1 == --help ]]
    exit
fi
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../../../.." && pwd)
input=$(cd "$1" && pwd)
mkdir -p "$2"
raw=$(cd "$2" && pwd)
[[ ! -e "$raw/lite" && ! -e "$raw/extra" ]] || { echo "Lite output exists" >&2; exit 1; }
mkdir "$raw/lite" "$raw/extra"
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
export OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$here/../ax:$root/sm120/kernels/dsa:$root/experiments/level2-sm120/e05-operator/prefill/native${PYTHONPATH:+:$PYTHONPATH}"
export LITE_LIBRARY="$tmp/lite.so"
nvcc -std=c++17 -O3 -gencode=arch=compute_120a,code=sm_120a --shared -Xcompiler -fPIC "$here/lite.cu" -o "$LITE_LIBRARY"
python3 -u "$here/collect.py" "$input" "$raw/lite/out"
python3 -u "$here/resident.py" "$input" "$raw/lite/validation"
python3 -u "$here/resident.py" "$input" "$raw/extra/validation" --extra
for panel in lite extra; do
    (cd "$raw/$panel" && find . -type f ! -name SHA256SUMS -print0 | LC_ALL=C sort -z | xargs -0 sha256sum > SHA256SUMS)
done
