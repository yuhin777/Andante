#!/usr/bin/env bash
# Reuse the paired RTL vectors or create them for an independent run.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../.."
out=${OB4_BUILD:-"$PWD/build/openbpu4-k32"}
if (( $# > 1 )); then
    echo "Usage: native.sh [K32_VECTORS.txt]" >&2
    exit 2
fi
mkdir -p "$out"
vectors=${1:-"$out/k32.txt"}
if (( $# == 0 )) && [[ ! -e $vectors ]]; then
    python3 -B "$here/vectors.py" --output "$vectors"
fi
sha256sum "$vectors"
"${NVCC:-nvcc}" -std=c++17 -O3 -arch=sm_120a "$here/native.cu" -o "$out/native_k32"
"$out/native_k32" "$vectors"
