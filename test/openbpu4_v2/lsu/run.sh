#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../.."
out=${OB4_BUILD:-"$PWD/build/openbpu4-v2"}/lsu
for source in test/openbpu4_baseline/tb_lsu_decode.sv "$here/tb_v2_lsu.sv"; do
    top=${source##*/}
    top=${top%.sv}
    mkdir -p "$out/$top"
    verilator --binary --timing --assert --build-jobs "${JOBS:-1}" \
        --Mdir "$out/$top" --top-module "$top" \
        rtl/openbpu4/baseline/openbpu4_{pkg,lsu_decode}.sv "$source"
    "$out/$top/V$top" +verilator+seed+1
done
