#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 2 && $# != 3 ]]; then
    echo "Usage: $0 VortexFPU.sv output-directory [e13-results]" >&2
    exit 2
fi
if [[ $(uname -s) == Darwin ]]; then
    SDKROOT="${SDKROOT:-$(xcrun --show-sdk-path)}"
    export SDKROOT
    export CPLUS_INCLUDE_PATH="$SDKROOT/usr/include/c++/v1${CPLUS_INCLUDE_PATH:+:$CPLUS_INCLUDE_PATH}"
fi
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../../../../.." && pwd)"
if [[ $# == 3 ]]; then e13="$(cd "$3" && pwd)"; fi
mkdir -p "$2"
out="$(cd "$2" && pwd)"
rtl="$root/openbpu4/rtl"
oracle="$root/openbpu4/test/folded/engine/engine.cpp"
# Import the existing C++ stimulus and independent numerical oracle only.
grep -qx 'struct Test {' "$oracle"
sed '/^struct Test {$/,$d' "$oracle" > "$out/oracle.inc"
verilator --cc --exe --build --assert --output-split 18000 --output-split-cfuncs 300 \
    --build-jobs "${JOBS:-2}" -CFLAGS "-std=c++17 -ffp-contract=off -I$out" \
    --top-module tb_fold_engine --Mdir "$out/obj" \
    "$1" "$rtl/core/openbpu4_pkg.sv" "$rtl/folded"/openbpu4_fold_{score,select,fetch,engine,ctrl}.sv \
    "$here/openbpu4_fold_boundary.sv" "$here/tb_fold_engine.sv" "$here/trace.cpp"
cd "$out"
for case in tiny merge; do
    ./obj/Vtb_fold_engine "$case"
    python3 "$here/metadata.py" "$case"
done

if [[ $# == 3 ]]; then
    for case in csa dots3 full-csa; do
        python3 -B "$here/panel.py" "$e13" "$case"
        ./obj/Vtb_fold_engine "$case"
        python3 "$here/metadata.py" "$case"
    done
fi
