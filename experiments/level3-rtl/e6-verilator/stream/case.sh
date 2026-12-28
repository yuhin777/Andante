#!/usr/bin/env bash
# Run from the repository root. Use a fresh case directory.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
build=$(realpath "$1")
out=$(realpath -m "$2")
family=$3 profile=$4 length=$5 requests=$6 heads=$7
deadline=80000000
if ((length > 524288)); then deadline=2000000000; fi
scope=full
mkdir -p "$out"
input=$out/input
ev=$out/evidence
mkdir "$ev"
exec > >(tee "$ev/commands.log") 2>&1
echo "CASE $family $profile $length $requests $heads"
date -u
export PYTHONDONTWRITEBYTECODE=1
unset OB4_SCHEDULE_TRACE
if [[ $family == index ]]; then
    scope=index
    ((heads==0))
    bash "$here/index/build.sh" "$input" "$profile" "$length" "$requests" > "$ev/prepare.log" 2>&1
else
    bash "$here/$family/build.sh" "$input" "$profile" "$length" "$requests" "$heads" > "$ev/prepare.log" 2>&1
fi
audit=$scope
if [[ ${OB4_SERIAL:-0} == 1 ]]; then
    [[ $family == csa && $scope == full ]]
    audit=triple
fi
python3 "$here/audit.py" "$input" "$requests" "$audit" > "$ev/images.json"
cp "$input/layout.h" "$ev/"
(cd "$input"; find . -type f -print0 | sort -z | xargs -0 sha256sum > "$ev/inputs.sha256"
    tar czf "$ev/programs.tgz" */code.bin */kernel.nm)
python3 "$here/service.py" "$out"
c++ -std=c++17 -O2 -Wall -Wextra -Werror "$out/check.cpp" -o "$out/check"
"$out/check"
cp openbpu4/sim/sim.cpp "$out/"
patch -F0 -d "$out" -p1 < "$here/host.patch"
inc=${VERILATOR_ROOT:-$(verilator --getenv VERILATOR_ROOT)}/include
test -f "$inc/verilated.h"
link() {
    local arm=$1 obj="$build/obj$1"
    test -f "$obj/Vtb_v2__ALL.a"
    g++ -I"$obj" -I"$inc" -I"$inc/vltstd" -I"$here" -I"$input" -Iopenbpu4/sim \
        -DVM_COVERAGE=0 -DVM_SC=0 -DVM_TRACE=0 -DVM_TRACE_FST=0 -DVM_TRACE_VCD=0 \
        -faligned-new -fcf-protection=none -std=c++17 -DFOLDED="$arm" -march=native -O3 \
        "$out/sim.cpp" "$obj/verilated.o" "$obj/verilated_threads.o" "$obj/Vtb_v2__ALL.a" \
        -pthread -latomic -o "$out/host$arm"
    sha256sum "$obj"/{verilated.o,verilated_threads.o,Vtb_v2__ALL.a} "$out/host$arm"
}
replay() {
    local arm=$1 mode=$2 raw=$out/$2
    echo "START $mode $(date -u +%FT%TZ)"
    "$out/host$arm" "$input" "$raw" "$mode" "$scope" "$deadline" > "$ev/$mode.log" 2> "$ev/$mode.err"
    (cd "$raw"; sha256sum *.bin > "$ev/$mode.sha256")
    "$input/fixture" check "$input" "$raw" "$mode" > "$ev/$mode.check" 2>&1
    tail -2 "$ev/$mode.check"
    grep '^TOTAL ' "$ev/$mode.log"
    echo "VERIFIED $mode $(date -u +%FT%TZ)"
}
g++ --version | head -1
"${CROSS_COMPILE:-riscv64-unknown-elf-}gcc" --version | head -1
link 0
if [[ ${PREPARE_ONLY:-0} == 1 ]]; then exit 0; fi
if [[ ${PARALLEL:-0} == 1 ]]; then
    replay 0 native &
    pid=$!
    (link 1; replay 1 mixed) &
    second=$!
    rc=0
    wait "$pid" || rc=1
    wait "$second" || rc=1
    ((rc==0)) || exit 1
else
    replay 0 native
    link 1
    replay 1 mixed
fi
if [[ $audit == triple ]]; then
    replay 1 serial
    cmp "$out/serial/output.bin" "$out/mixed/output.bin"
fi
(cd "$input"; sha256sum -c --quiet "$ev/inputs.sha256")
echo VERIFIED_PAIR
