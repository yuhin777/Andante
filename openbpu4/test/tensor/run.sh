#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../.."
out=${OB4_BUILD:-"$PWD/build/openbpu4"}/tensor
mkdir -p "$out"
grep -E '^openbpu4/rtl/(allegro/|(tensor/openbpu4_(direct_fetch|k32)|core/openbpu4_(pkg|tensor_pkg|tc_)))' \
    openbpu4/rtl/files.f > "$out/files.f"
verilator --binary -j "${JOBS:-4}" --assert --timing --top-module tb_v2_tensor \
    --Mdir "$out/obj" -f "$out/files.f" "$here/tb_v2_tensor.sv"
case ${1:-all} in
    all) "$out/obj/Vtb_v2_tensor"
         "$out/obj/Vtb_v2_tensor" +reserve
         "$out/obj/Vtb_v2_tensor" +free_service ;;
    free) "$out/obj/Vtb_v2_tensor" +free_service ;;
    contention) "$out/obj/Vtb_v2_tensor" ;;
    *) echo "usage: run.sh [all|free|contention]" >&2; exit 2 ;;
esac
