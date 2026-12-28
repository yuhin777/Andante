#!/usr/bin/env bash
set -euo pipefail
build=$(realpath "$1")
out=$(realpath "$2")
here=$(cd "$(dirname "$0")/.." && pwd)
arm=$3
obj=$build/obj$arm
dir=$out/link$arm
mkdir "$dir"
python3 -B "$here/service.py" "$dir"
c++ -std=c++17 -O2 -Wall -Wextra -Werror "$dir/check.cpp" -o "$dir/check"
"$dir/check"
cp openbpu4/sim/sim.cpp "$dir/"
patch -F0 -d "$dir" -p1 < "$here/host.patch"
patch -F0 -d "$dir" -p1 < "$here/one/host.patch"
inc=${VERILATOR_ROOT:-$(verilator --getenv VERILATOR_ROOT)}/include
test -f "$inc/verilated.h"
g++ -I"$obj" -I"$inc" -I"$inc/vltstd" -I"$here" -I"$here/one" -I"$out/input" -Iopenbpu4/sim \
    -DVM_COVERAGE=0 -DVM_SC=0 -DVM_TRACE=0 -DVM_TRACE_FST=0 -DVM_TRACE_VCD=0 \
    -faligned-new -fcf-protection=none -std=c++17 -DFOLDED="$arm" -march=native -O3 \
    "$dir/sim.cpp" "$obj/verilated.o" "$obj/verilated_threads.o" "$obj/Vtb_v2__ALL.a" \
    -pthread -latomic -o "$out/host$arm"
sha256sum "$dir/sim.cpp" "$obj"/{verilated.o,verilated_threads.o,Vtb_v2__ALL.a} "$out/host$arm"
