#!/usr/bin/env bash
# Replay validated two-request CSA cases on the technology-bound cluster.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../../.."
export OB4_BUILD=$PWD/build JOBS=${JOBS:-4}
export WORKERS=2 OPT_TOPK=1 OPT_PACK=1 SINK_ONLY=0 TIES=0
src=$PWD/experiments/level3-rtl/e12-kernel-performance/folded
out=$PWD/activity
mkdir "$out"
integration/openbpu4/baseline/prepare-fpu.sh --if-needed
bound=$PWD/build/bound
if [[ ${LOGICAL_BANKS:-0} == 1 ]]; then
    python3 -B "$here/../asap7/banks.py" --out build/bound
    cp "$bound/counts.json" "$out/"
    memory_sources=("-I$bound")
else
    options=()
    if [[ ${PACKED:-0} == 1 ]]; then options+=(--packed); fi
    python3 "$here/../memory/bind.py" --out build/bound "${options[@]}"
    memory_sources=("$bound/sram_model.sv")
fi
python3 "$here/monitor.py" instrument "$bound"
sha256sum "$bound"/* "$here"/*.* build/VortexFPU.sv >"$out/instrumentation.sha256"
verilator --version
for arm in 0 1; do
    obj=$PWD/build/obj$arm
    mkdir "$obj"
    touch "$obj/bind.cpp"
    verilator --cc --assert -O3 --output-split 20000 --output-split-cfuncs 400 \
        --top-module tb_folded --Mdir "$obj" "-GENABLE_FOLD=1'b$arm" \
        build/VortexFPU.sv "${memory_sources[@]}" -f build/bound/files.f "$bound/tb_folded.sv" \
        --exe "$bound/driver.cpp" "$obj/bind.cpp" \
        -CFLAGS "-std=c++17 -march=native -DFOLDED=$arm -I$src -I$here"
    python3 "$here/monitor.py" generate "$obj"
    make -C "$obj" -f Vtb_folded.mk -j "${BUILD_JOBS:-$JOBS}" OPT_FAST=-O3 Vtb_folded \
        >"$out/build-$arm.log" 2>&1 || { tail -30 "$out/build-$arm.log"; exit 1; }
    sha256sum "$obj/bind.cpp" "$obj/Vtb_folded" >>"$out/instrumentation.sha256"
    echo "Compiled $arm"
done
deadline=30000000
lengths="49152 24576"
unset HEAD_BATCHES MATRIX_PROFILE
if [[ ${CSA64:-0} == 1 ]]; then
    export MATRIX_PROFILE=CSA HEAD_BATCHES=8
    deadline=500000000
    lengths="32768"
fi
for n in ${LENGTHS:-$lengths}; do
    "$src/build.sh" "$PWD/build/$n" "$n"
    (cd "build/$n" && sha256sum input.bin */code.bin) >"$out/$n.sha256"
    if [[ ${CSA64:-0} == 1 ]]; then
        (cd "build/$n" && sha256sum shape) >>"$out/$n.sha256"
        "build/$n/fixture" selftest "build/$n" "$n" >"$out/$n.preflight"
    fi
    mkdir "$out/$n"
    for mode in native idle serial mixed; do echo "$n $mode" >>"$out/cases"; done
done
export out deadline
replay_activity() {
    set -euo pipefail
    local n=$1 mode=$2 arm=1
    if [[ $mode == native ]]; then arm=0; fi
    local dir=$out/$n/$mode
    "build/obj$arm/Vtb_folded" "build/$n" "$dir" "$mode" full "$deadline" >"$dir.log" 2>"$dir.err" || {
        tail -n10 "$dir.log" "$dir.err"; return 1
    }
    "build/$n/fixture" check "$dir" "$n" "$mode" >"$dir.check"
    grep "^PASS $mode $n " "$dir.check"
    grep '^TOTAL ' "$dir.log"
    (cd "$dir" && sha256sum *.bin >samples.sha256 && gzip -1 activity.txt *.bin)
}
export -f replay_activity
xargs -P "$JOBS" -n2 bash -c 'replay_activity "$@"' _ <"$out/cases"
