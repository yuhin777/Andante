#!/usr/bin/env bash
# Require the registered production kernel images in every object or launcher supplied.
set -euo pipefail
: "${1:?supply an attention object or executable}"
cuobjdump=${CUDA_INSTALL_PATH:-/usr/local/cuda-13.2}/bin/cuobjdump
temp=$(mktemp -d)
trap 'rm -rf -- "$temp"' EXIT
ptx=2aebf8c25741ce9c3db1249c26ed2917b76ebb9739b3148dce94f1b4154cc21b
cubin=c43e9ee2a43d3cd4eac060023967d4e7cceb54585e0c5bf3e2e1928d6b49717c
for input in "$@"; do
    image=$(realpath "$input")
    dir=$(mktemp -d "$temp/images.XXXXXXXX")
    (
        cd "$dir"
        "$cuobjdump" -xelf all -xptx all "$image"
        sha256sum -- *.cubin > cubin.sha256
        sha256sum -- *.ptx > ptx.sha256
        grep "^$cubin " cubin.sha256
        grep "^$ptx " ptx.sha256
        sha256sum "$image"
    )
done
