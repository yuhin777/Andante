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

# A staged checkout without Git can supply an identical unmodified source.
if [[ -n ${OB4_ROUTER_REF:-} ]]; then
    cp "$OB4_ROUTER_REF" "$out/original.sv"
else
    git show "44de0b4:$rtl/openbpu4_cmd_router.sv" >"$out/original.sv"
fi
python3 - "$out/original.sv" "$out/reference_cmd_router.sv" <<'PY'
import hashlib
import pathlib
import sys
source, target = map(pathlib.Path, sys.argv[1:])
raw = source.read_bytes()
if hashlib.sha256(raw).hexdigest() != "6b69181158bddaffcb96ca08b0793531345ce862ec781b01f823cbeafa955f54":
    raise SystemExit("Expected the 44de0b4 Router")
target.write_bytes(raw.replace(b"module openbpu4_cmd_router ", b"module reference_cmd_router ", 1))
PY

for fold in 0 1; do
    verilator --binary --timing --assert --build-jobs "${JOBS:-2}" --top-module tb_router_attention \
        --Mdir "$out/build-$fold" "-GENABLE_FOLD=1'b$fold" "$rtl/openbpu4_pkg.sv" \
        "$rtl/openbpu4_cmd_router.sv" "$out/reference_cmd_router.sv" "$here/tb_router_attention.sv"
    "$out/build-$fold/Vtb_router_attention"
done
