#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd)
source_dir=${VORTEX_SOURCE:-$root/build/vortex}
build_dir=${VORTEX_BUILD:-$root/build/vortex-rv32}
pin=7fe19369587c087f902c3e2bc2add612aa910a95
if [[ ! -e "$source_dir" ]]; then
    mkdir -p "$(dirname "$source_dir")"
    git clone --branch v3.0 --depth 1 https://github.com/vortexgpgpu/vortex.git "$source_dir"
fi
[[ $(git -C "$source_dir" rev-parse HEAD) == "$pin" ]] || { echo "Unexpected Vortex revision" >&2; exit 1; }
patch=$root/integration/vortex/OpenBPU3.patch
if ! git -C "$source_dir" apply --reverse --check "$patch" 2>/dev/null; then
    git -C "$source_dir" apply --check "$patch"
    git -C "$source_dir" apply "$patch"
fi
git -C "$source_dir" submodule update --init --recursive
source_dir=$(cd "$source_dir" && pwd)
mkdir -p "$build_dir"
cd "$build_dir"
"$source_dir/configure" --xlen=32 --tooldir="${VORTEX_TOOLS:-$HOME/tools}"
mkdir -p tests/regression/vortex_blackwell_smoke
cp "$root/integration/vortex/smoke/Makefile" tests/regression/vortex_blackwell_smoke/
