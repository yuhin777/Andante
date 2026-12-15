#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../.."
out=${OB4_BUILD:-"$PWD/build/openbpu4-v2"}/tensor
mkdir -p "$out"
grep -E '^rtl/(allegro/|openbpu4/(v2/openbpu4_(direct_fetch|k32)|baseline/openbpu4_(pkg|tensor_pkg|tc_)))' \
    rtl/openbpu4/baseline/files.f > "$out/files.f"
verilator --binary -j "${JOBS:-4}" --assert --timing --top-module tb_v2_tensor \
    --Mdir "$out/obj" -f "$out/files.f" "$here/tb_v2_tensor.sv"
case ${1:-all} in
    all) "$out/obj/Vtb_v2_tensor"
         "$out/obj/Vtb_v2_tensor" +free_service ;;
    free) "$out/obj/Vtb_v2_tensor" +free_service ;;
    contention) "$out/obj/Vtb_v2_tensor" ;;
    *) echo "usage: run.sh [all|free|contention]" >&2; exit 2 ;;
esac
