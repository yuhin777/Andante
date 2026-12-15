#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../.."
export OB4_BUILD=${OB4_BUILD:-"$PWD/build/openbpu4-v2"}
out="$OB4_BUILD/isa"
mkdir -p "$out"
common=(--binary --timing --assert --output-split 18000 --output-split-cfuncs 300 --build-jobs "${JOBS:-4}")
bench() {
    local top=$1 name=$2
    shift 2
    verilator "${common[@]}" --top-module "$top" --Mdir "$out/$name" "$@" "$here/$top.sv"
    "$out/$name/V$top"
}
barrier() {
    bench tb_v2_barrier barrier rtl/openbpu4/baseline/openbpu4_{pkg,barrier_unit}.sv
}
router() {
    bench tb_v2_router "$1" rtl/openbpu4/baseline/openbpu4_{pkg,cmd_router}.sv "${@:2}"
}
simt() {
    integration/openbpu4/baseline/prepare-fpu.sh --if-needed
    bench tb_v2_simt "$1" "$OB4_BUILD/VortexFPU.sv" \
        rtl/openbpu4/baseline/openbpu4_{pkg,divider,int_lane,lsu_decode,lsu_port,wb_arbiter,simt_fpu,simt_core}.sv \
        "${@:2}"
}
case ${1:-all} in
    barrier) barrier ;;
    router) router router ;;
    compact) router compact "-GCOMPACT_STATUS=1'b1" ;;
    disabled) router disabled "-GENABLE_K32=1'b0" "-GENABLE_DIRECT=1'b0" "-GENABLE_VEC=1'b0" ;;
    simt) simt simt ;;
    attention) simt attention "-GATTENTION_ONLY=1'b1" ;;
    simt-disabled) simt simt-disabled "-GENABLE_VEC=1'b0" "-GENABLE_FOLD=1'b0" ;;
    all)
        barrier
        router router
        router compact "-GCOMPACT_STATUS=1'b1"
        router disabled "-GENABLE_K32=1'b0" "-GENABLE_DIRECT=1'b0" "-GENABLE_VEC=1'b0"
        simt simt
        simt attention "-GATTENTION_ONLY=1'b1"
        simt simt-disabled "-GENABLE_VEC=1'b0" "-GENABLE_FOLD=1'b0"
        ;;
    *) echo "usage: run.sh [barrier|router|compact|disabled|simt|attention|simt-disabled|all]" >&2; exit 2 ;;
esac
