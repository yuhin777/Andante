#!/usr/bin/env bash
# Build the pinned FlashGPU-Sim publication runtime in a new directory.
set -eo pipefail
model=$(cd "$(dirname "$0")" && pwd)
export CUDA_INSTALL_PATH=${CUDA_INSTALL_PATH:-/usr/local/cuda-13.2}
export PATH="$CUDA_INSTALL_PATH/bin:$PATH"
# Optional locally extracted Ubuntu packages for hosts without build dependencies.
if [[ -n ${DEPS_PREFIX:-} ]]; then
    export PATH="$DEPS_PREFIX/usr/bin:$PATH"
    export BISON_PKGDATADIR="$DEPS_PREFIX/usr/share/bison" M4="$DEPS_PREFIX/usr/bin/m4"
    export CPATH="$DEPS_PREFIX/usr/include${CPATH:+:$CPATH}"
    export LIBRARY_PATH="$DEPS_PREFIX/usr/lib/x86_64-linux-gnu${LIBRARY_PATH:+:$LIBRARY_PATH}"
fi
case ${1:-} in
    rtx5090-csa|andante-sm120-csa)
        target=$1
        shift
        exec bash "$model/rtx5090/build-release.sh" "--$target" "$@"
        ;;
    andante-sm120|andante-b)
        shift
        exec bash "$model/rtx5090/build-release.sh" --andante-sm120 "$@"
        ;;
    rtx5090)
        shift
        exec bash "$model/rtx5090/build-release.sh" --timing "$@"
        ;;
    release-forward)
        shift
        exec bash "$model/rtx5090/build-release.sh" "$@"
        ;;
    *)
        echo "Usage: $0 {rtx5090|andante-sm120|rtx5090-csa|andante-sm120-csa|release-forward} NEW_DIRECTORY" >&2
        exit 2
        ;;
esac
