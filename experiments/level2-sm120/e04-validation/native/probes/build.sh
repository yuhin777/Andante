#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [[ -n "${NVCC:-}" ]]; then
    :
elif [[ -n "${CUDA_HOME:-}" ]]; then
    NVCC="$CUDA_HOME/bin/nvcc"
elif command -v nvcc >/dev/null 2>&1; then
    NVCC="$(command -v nvcc)"
else
    NVCC="/usr/local/cuda/bin/nvcc"
fi

if [[ ! -x "$NVCC" ]]; then
    echo "error: nvcc not found or not executable: $NVCC (set CUDA_HOME or NVCC)" >&2
    exit 1
fi

ARCH="${ARCH:-sm_120a}"
OUT_DIR="${OUT_DIR:-$SCRIPT_DIR/build}"

mkdir -p "$OUT_DIR"

FLAGS=(-std=c++17 -O3 -arch="$ARCH" -I"$SCRIPT_DIR" -Xcompiler -Wall)

for name in probe_clock probe_units probe_launch probe_memory; do
    SRC="$SCRIPT_DIR/${name}.cu"
    BIN="$OUT_DIR/${name}"
    echo "[build] $NVCC ${FLAGS[*]} $SRC -o $BIN"
    "$NVCC" "${FLAGS[@]}" "$SRC" -o "$BIN"
done

echo "[ok] Built all probes under $OUT_DIR"
