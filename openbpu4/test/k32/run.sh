#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../.."
out=${OB4_BUILD:-"$PWD/build/openbpu4"}
mkdir -p "$out"
python3 -B "$here/vectors.py" --output "$out/k32.txt"
verilator --binary -j "${JOBS:-4}" --assert --timing --top-module tb_k32 \
    --Mdir "$out/k32" -f openbpu4/test/k32/files.f "$here/tb_k32.sv"
"$out/k32/Vtb_k32" "+vectors=$out/k32.txt"
