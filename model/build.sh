#!/usr/bin/env bash
# Build the E4 runtime in a disposable checkout, or resume a previous build.
set -eo pipefail
model=$(cd "$(dirname "$0")" && pwd)
cd "${1:?pass a disposable FlashGPU-Sim checkout}"
pin=b3378cb9585c7fda0a5088100f7c5cdb60f4b0bd
if [[ $(git rev-parse HEAD) != "$pin" ]]; then
    echo "FlashGPU-Sim revision $pin is required." >&2
    exit 2
fi
if git apply --reverse --check "$model/flashgpu-sm120.patch" 2>/dev/null; then
    echo "Found the E4 patch in the checkout."
elif [[ -z $(git status --porcelain) ]]; then
    git apply "$model/flashgpu-sm120.patch"
else
    echo "Use a clean checkout or resume the patched E4 checkout." >&2
    exit 2
fi
export CUDA_INSTALL_PATH=${CUDA_INSTALL_PATH:-/usr/local/cuda-13.2}
export PATH="$CUDA_INSTALL_PATH/bin:$PATH"
# Optional locally extracted Ubuntu packages for hosts without build dependencies.
if [[ -n ${DEPS_PREFIX:-} ]]; then
    export PATH="$DEPS_PREFIX/usr/bin:$PATH"
    export BISON_PKGDATADIR="$DEPS_PREFIX/usr/share/bison" M4="$DEPS_PREFIX/usr/bin/m4"
    export CPATH="$DEPS_PREFIX/usr/include${CPATH:+:$CPATH}"
    export LIBRARY_PATH="$DEPS_PREFIX/usr/lib/x86_64-linux-gnu${LIBRARY_PATH:+:$LIBRARY_PATH}"
fi
source setup_environment
make -j"${JOBS:-8}"
