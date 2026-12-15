#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../.."
out=${OB4_BUILD:-"$PWD/build/openbpu4-k32"}
mkdir -p "$out"
python3 -B "$here/vectors.py" --output "$out/k32.txt"
verilator --binary -j "${JOBS:-4}" --assert --timing --top-module tb_k32 \
    --Mdir "$out/obj" -f test/openbpu4_v2/k32/files.f "$here/tb_k32.sv"
"$out/obj/Vtb_k32" "+vectors=$out/k32.txt"
