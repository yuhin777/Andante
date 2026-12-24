#!/usr/bin/env bash
# Verilator checks for the production two-row streaming engine.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../.."
target=${1:-all}
case "$target" in
    all|select|fetch|engine|context) ;;
    *) echo "usage: $0 [all|select|fetch|engine|context [ties|case.tile [fault]]]" >&2; exit 2 ;;
esac
export OB4_BUILD=${OB4_BUILD:-$PWD/build/openbpu4}
mkdir -p "$OB4_BUILD"
OB4_BUILD=$(cd "$OB4_BUILD" && pwd)
stream=openbpu4/rtl/streaming
selector=("$stream"/openbpu4_{heap,order,stream_select}.sv)
fetch=(openbpu4/rtl/core/openbpu4_pkg.sv "$stream/openbpu4_stream_fetch.sv")
flags=(--cc --exe --build --assert --build-jobs "${JOBS:-4}" -CFLAGS "-std=c++17")
if [[ $target == all || $target == select ]]; then
    out="$OB4_BUILD/stream-select"
    verilator --lint-only -Wall --assert --top-module openbpu4_stream_select "${selector[@]}"
    verilator "${flags[@]}" --top-module tb_select --Mdir "$out" "${selector[@]}" \
        "$here/tb_select.sv" "$here/select.cpp"
    "$out/Vtb_select"
fi
if [[ $target == all || $target == fetch ]]; then
    out="$OB4_BUILD/stream-fetch"
    verilator "${flags[@]}" --top-module openbpu4_stream_fetch --Mdir "$out" \
        "${fetch[@]}" "$here/fetch.cpp"
    "$out/Vopenbpu4_stream_fetch"
fi
if [[ $target == all || $target == engine || $target == context ]]; then
    openbpu4/tools/prepare-fpu.sh --if-needed
    driver=engine
    if [[ $target == context ]]; then driver=context; fi
    out="$OB4_BUILD/stream-$driver"
    verilator "${flags[@]}" --top-module tb_stream --Mdir "$out" \
        "$OB4_BUILD/VortexFPU.sv" "${fetch[@]}" "${selector[@]}" \
        openbpu4/rtl/allegro/dot/blackwell_dot_{signed_reduce_tree,fp32_pack}.sv \
        openbpu4/rtl/folded/openbpu4_{cim_d32,cim_k64,fold_score,fold_engine}.sv \
        "$here/tb_stream.sv" "$here/$driver.cpp"
    if [[ $target == context ]]; then
        shift
        if (( $# == 0 )); then set -- ties; fi
        "$out/Vtb_stream" "$@"
    else
        python3 -B -m openbpu4.test.streaming.model > "$out/tiles.txt"
        "$out/Vtb_stream" < "$out/tiles.txt"
    fi
fi
