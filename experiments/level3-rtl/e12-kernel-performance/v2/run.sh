#!/usr/bin/env bash
# Compile and time the same Main binary on two independent V2 builds.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../../.."
base=${1:?usage: run.sh NEW_DIRECTORY [csa24|csa24x32|csa88|dots3]}
case ${2:-csa24} in
    csa24) export HISTORY=24576 HEAD_BATCHES=2 DOTS3=0 ;;
    csa24x32) export HISTORY=24576 HEAD_BATCHES=4 DOTS3=0 ;;
    csa88) export HISTORY=90112 HEAD_BATCHES=8 DOTS3=0 ;;
    dots3) export HISTORY=14336 HEAD_BATCHES=1 DOTS3=1 ;;
    *) exit 2 ;;
esac
if ((DOTS3)) && [[ ${CSA_SCHEDULE:-reference} != reference ]]; then
    echo "CSA schedules do not apply to dots3" >&2
    exit 2
fi
case ${OB4_CORE_PS-5000} in
    5000|3333|2500|2000) ;;
    *) echo "OB4_CORE_PS must be 5000, 3333, 2500 or 2000" >&2; exit 2 ;;
esac
if [[ ${CSA_SCORES:-ddr} != ddr || ${CSA_HISTOGRAM:-scalar} != scalar ]]; then
    echo "Use native_controls.sh after the DDR pair to measure SMEM scores" >&2
    exit 2
fi
mkdir "$base"
base=$(cd "$base" && pwd)
export JOBS=${JOBS:-8} OB4_BUILD="$base/build"
out=$base/evidence
input=$base/input
mkdir "$out"
{
    date -u
    uname -a
    verilator --version
    "${CROSS_COMPILE:-riscv64-unknown-elf-}gcc" --version
    "${CXX:-c++}" --version
    echo "HISTORY=$HISTORY HEAD_BATCHES=$HEAD_BATCHES DOTS3=$DOTS3 JOBS=$JOBS CSA_SCHEDULE=${CSA_SCHEDULE:-reference}" \
        "RF_ADDR_BITS=7 F_WORD_BITS=32 OB4_CORE_PS=${OB4_CORE_PS-5000} AXI_SLOT_PS=5000"
} >"$out/environment"
integration/openbpu4/baseline/prepare-fpu.sh
sha256sum "$OB4_BUILD/VortexFPU.sv" >"$out/fpu.sha256"
mapfile -t rtl <rtl/openbpu4/baseline/files.f
sha256sum "${rtl[@]}" rtl/openbpu4/baseline/files.f \
    integration/openbpu4/baseline/{prepare-fpu.sh,vortex-fpu.patch} \
    "$here"/{*.S,*.inc,*.h,*.cpp,*.sh,*.sv,*.svh,*.py} "$here"/common/{*.S,*.h,kernel.ld} \
    test/openbpu4_v2/kernel/{check_issuer,check_schedule,check_replay}.py \
    >"$out/source.sha256"
if ((DOTS3)); then
    "$here/dots3/build.sh" "$input" >"$out/prepare.log" 2>&1
    sha256sum "$here"/dots3/{*.S,*.h,*.cpp,*.sh,*.py} \
        test/openbpu4_andante/score/arithmetic.h >>"$out/source.sha256"
    cp "$input/SHA256SUMS" "$out/dots3-inputs.sha256"
else
    "$here/assemble.sh" "$input" "$HISTORY" "$HEAD_BATCHES"
    case ${CSA_SCHEDULE:-reference} in
        overlap|combined) check=check_schedule.py ;;
        *) check=check_issuer.py ;;
    esac
    python3 -B "test/openbpu4_v2/kernel/$check" "$input" "$HEAD_BATCHES" >"$out/issuer.log"
    "${CXX:-c++}" -std=c++17 -O3 -ffp-contract=off -Wall -Wextra -Werror \
        -DHISTORY="$HISTORY" -DHEAD_BATCHES="$HEAD_BATCHES" "$here/fixture.cpp" -o "$input/fixture"
    "$input/fixture" prepare "$input" "$HISTORY" >"$out/prepare.log" 2>&1
fi
(cd "$input" && sha256sum *.bin fixture */code.bin */main.bin >"$out/inputs.sha256" &&
    tar -czf "$out/programs.tgz" */{code.bin,kernel.nm,kernel.dump} */main.bin)
arm() {
    local mode=$1 cfg=$2
    local dir=$base/raw-$mode sim=$OB4_BUILD/obj$cfg/Vtb_v2
    "$here/sim.sh" "$OB4_BUILD" "$cfg" >"$out/$mode.build" 2>&1 || {
        tail -25 "$out/$mode.build" >&2
        return 1
    }
    sha256sum "$sim" >"$out/$mode.sha256"
    echo "Starting $mode"
    "$sim" "$input" "$dir" "$mode" full 80000000 >"$out/$mode.log" 2>"$out/$mode.err" || {
        tail -12 "$out/$mode.err" >&2
        return 1
    }
    (cd "$dir" && sha256sum *.bin >samples.sha256)
    local check_args=("$dir" "$HISTORY" "$mode")
    if ((DOTS3)); then check_args=("$input" "$dir" "$mode"); fi
    "$input/fixture" check "${check_args[@]}" >"$out/$mode.check" 2>&1 || {
        tail -20 "$out/$mode.check" >&2
        return 1
    }
    tail -1 "$out/$mode.check"
    tail -1 "$out/$mode.log"
    gzip -1 "$dir/activity.tsv"
    if [[ -f $dir/schedule.txt ]]; then gzip -1c "$dir/schedule.txt" > "$out/$mode.txt.gz"; fi
    if ((DOTS3)); then
        gzip -1 "$dir"/*.bin
        mv "$dir" "$out/$mode"
    else
        python3 -B "$here/retain.py" "$dir" "$input" "$HISTORY" "$out/$mode"
    fi
}
# Use two disjoint builds and independent simulators. Every arm uses one
# continuous clock across its own configuration and launches.
export JOBS=$((JOBS > 1 ? JOBS/2 : 1))
arm native 0 & native_pid=$!
arm mixed 1 & mixed_pid=$!
failed=0
wait "$native_pid" || failed=1
wait "$mixed_pid" || failed=1
exit "$failed"
