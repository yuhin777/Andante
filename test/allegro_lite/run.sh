#!/usr/bin/env bash
# Run on the RTL verification host.
set -euo pipefail
project=$(cd "$(dirname "$0")/../.." && pwd)
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
cd "$project"
sources=()
while read -r source; do sources+=("$project/$source"); done < rtl/allegro_lite/files.f
verilator --lint-only --top-module allegro_lite_bf16_mma "${sources[@]}"
cd "$work"
python3 "$project/test/allegro_lite/vectors.py"
verilator --binary --timing --assert -j "${JOBS:-4}" --top-module bf16_mma_tb \
    "${sources[@]}" "$project/test/allegro_lite/bf16_mma_tb.sv"
./obj_dir/Vbf16_mma_tb
