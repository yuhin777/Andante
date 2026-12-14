#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../.."
export OB4_BUILD=${OB4_BUILD:-"$PWD/build/openbpu4-v2"}
mkdir -p "$OB4_BUILD"
OB4_BUILD=$(cd "$OB4_BUILD" && pwd)
integration/openbpu4/baseline/prepare-fpu.sh --if-needed
out="$OB4_BUILD/vector-cancel"
mkdir -p "$out"
grep -E '^rtl/(allegro/|openbpu4/(v2/openbpu4_(direct_fetch|k32|vec)|baseline/openbpu4_(pkg|tensor|tc_|tmem_)))' \
    rtl/openbpu4/baseline/files.f > "$out/files.f"
verilator --binary --timing --assert --build-jobs "${JOBS:-1}" --Mdir "$out" \
    --top-module tb_vec_cancel "$OB4_BUILD/VortexFPU.sv" -f "$out/files.f" "$here/tb_vec_cancel.sv"
"$out/Vtb_vec_cancel"
