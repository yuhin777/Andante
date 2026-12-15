#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../.."
rtl=rtl/openbpu4/baseline
out=$(mktemp -d)
trap 'rm -rf "$out"' EXIT
if [[ $(uname) == Darwin ]]; then
    export CPLUS_INCLUDE_PATH="$(xcrun --show-sdk-path)/usr/include/c++/v1"
fi

for fold in 0 1; do
    verilator --binary --timing --assert --build-jobs "${JOBS:-2}" --top-module tb_router_attention \
        --Mdir "$out/build-$fold" "-GENABLE_FOLD=1'b$fold" "$rtl/openbpu4_pkg.sv" \
        "$rtl/openbpu4_cmd_router.sv" "$here/tb_router_attention.sv"
    "$out/build-$fold/Vtb_router_attention"
done
