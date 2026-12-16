#!/usr/bin/env bash
# Assemble all seven BF16 launch images and verify common Main bytes.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
if [[ $# != 1 ]]; then echo "Usage: assemble.sh OUT" >&2; exit 2; fi
out=$1
mkdir -p "$out"
out=$(cd "$out" && pwd)
sed -n '/^\.macro /,/^\.endm/p' "$here/../common/scalar.inc" > "$out/common.inc"
source "$here/../common/build-images.sh"
build_images "$here" "$out" 0 0 -DCSA_K=2048 -DCSA_TOPK_12K=0 -I"$out"
