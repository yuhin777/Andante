#!/usr/bin/env bash
# Frequency sensitivity at fixed absolute AXI bandwidth and latency.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../../.."
src=$PWD/experiments/level3-rtl/e12-kernel-performance/folded
export JOBS=${JOBS:-4} WORKERS=2 OPT_PACK=1 OPT_TOPK=1 TIES=0 SINK_ONLY=0
export OB4_BUILD=$PWD/build
out=$PWD/service
mkdir "$out" "$OB4_BUILD"
integration/openbpu4/baseline/prepare-fpu.sh --if-needed
python3 "$here/adapter.py" "$src/sim.cpp" "$OB4_BUILD/driver.cpp"
cp "$OB4_BUILD/driver.cpp" "$out/"
verilator --version
sha256sum "$src"/{sim.cpp,tb_folded.sv} "$OB4_BUILD"/{driver.cpp,VortexFPU.sv} >"$out/design.sha256"
for arm in ${ARMS:-0}; do
    [[ $arm == 0 || $arm == 1 ]]
    obj=$OB4_BUILD/obj$arm
    verilator --cc --assert -O3 --output-split 20000 --output-split-cfuncs 400 \
        --top-module tb_folded --Mdir "$obj" "-GENABLE_FOLD=1'b$arm" \
        "$OB4_BUILD/VortexFPU.sv" -f rtl/openbpu4/baseline/files.f "$src/tb_folded.sv" \
        --exe "$OB4_BUILD/driver.cpp" -CFLAGS "-std=c++17 -march=native -DFOLDED=$arm -I$src"
    make -C "$obj" -f Vtb_folded.mk -j "$JOBS" OPT_FAST=-O3 Vtb_folded \
        >"$out/build-$arm.log" 2>&1 || { tail -30 "$out/build-$arm.log"; exit 1; }
    sha256sum "$obj/Vtb_folded" >>"$out/design.sha256"
done
export deadline=40000000
lengths="49152 24576"
unset MATRIX_PROFILE HEAD_BATCHES
if [[ ${CSA64:-0} == 1 ]]; then
    export MATRIX_PROFILE=CSA HEAD_BATCHES=8 deadline=500000000
    lengths=32768
fi
for n in $lengths; do
    "$src/build.sh" "$OB4_BUILD/$n" "$n"
    (cd "$OB4_BUILD/$n" && sha256sum input.bin */code.bin) >"$out/$n.sha256"
    if [[ ${CSA64:-0} == 1 ]]; then
        (cd "$OB4_BUILD/$n" && sha256sum shape) >>"$out/$n.sha256"
        "$OB4_BUILD/$n/fixture" selftest "$OB4_BUILD/$n" "$n" >"$out/$n.preflight"
    fi
    for ratio in ${RATIOS:-1/1 5/4 3/2}; do
        [[ $ratio =~ ^[1-9][0-9]*/[1-9][0-9]*$ ]]
        for arm in ${ARMS:-0}; do
            modes=native
            if [[ $arm == 1 ]]; then modes=${ACTIVE_MODES:-mixed}; fi
            for mode in $modes; do
                echo "$arm $mode $n ${ratio%/*} ${ratio#*/}" >>"$out/cases"
            done
        done
    done
done
export out
replay_service() {
    set -euo pipefail
    local arm=$1 mode=$2 n=$3
    export CORE_NUM=$4 CORE_DEN=$5
    local dir="$out/$mode-$n-$4-$5"
    "$OB4_BUILD/obj$arm/Vtb_folded" "$OB4_BUILD/$n" "$dir" "$mode" full "$deadline" \
        >"$dir.log" 2>"$dir.err" || { tail -n10 "$dir.log" "$dir.err"; return 1; }
    "$OB4_BUILD/$n/fixture" check "$dir" "$n" "$mode" >"$dir.check"
    grep "^PASS $mode $n " "$dir.check"
    echo "$mode $n $4/$5 $(grep '^TOTAL ' "$dir.log")"
    (cd "$dir" && sha256sum *.bin >samples.sha256 && gzip -1 *.bin)
}
export -f replay_service
xargs -P "$JOBS" -n5 bash -c 'replay_service "$@"' _ <"$out/cases"
