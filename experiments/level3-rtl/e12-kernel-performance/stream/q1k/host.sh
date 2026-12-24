#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../../../.." && pwd)
out=$(cd "$1" && pwd)
common=(-std=c++17 -O2 -pthread -I"$out" -I"$here" -I"$repo/openbpu4/fpga/u250")
case "$2" in
board|check|mock)
    python3 -B "$here/host.py" "$out" board
    common+=(-Wall -Wextra -Werror)
    if [[ $2 == mock ]]; then
        python3 -B "$here/host.py" "$out" mock
        "${CXX:-g++}" "${common[@]}" -DOB4_HOST_TEST "$here/mock.cpp" -o "$out/mock"
        "$out/mock" "$out"
    elif [[ $2 == check ]]; then
        "${CXX:-g++}" "${common[@]}" -DOB4_HOST_TEST "$here/board.cpp" -o "$out/check"
    else
        xrt=${XILINX_XRT:?Source the XRT environment before compiling the board host}
        "${CXX:-g++}" "${common[@]}" -isystem "$xrt/include" "$here/board.cpp" \
            -L"$xrt/lib" -lxrt_coreutil -luuid -o "$out/board"
    fi
    ;;
sim)
    obj=$(cd "$3" && pwd)
    inc=${VERILATOR_ROOT:-$(verilator --getenv VERILATOR_ROOT)}/include
    python3 -B "$here/host.py" "$out" sim
    "${CXX:-g++}" "${common[@]}" -I"$obj" -I"$inc" -I"$inc/vltstd" -I"$repo/openbpu4/sim" \
        -DVM_COVERAGE=0 -DVM_SC=0 -DVM_TRACE=0 -DVM_TRACE_FST=0 -DVM_TRACE_VCD=0 \
        -DFOLDED=1 -march=native "$out/sim.cpp" "$obj/verilated.o" "$obj/verilated_threads.o" \
        "$obj/Vtb_v2__ALL.a" -latomic -o "$out/sim"
    ;;
*) echo "usage: host.sh CASE {check|mock|board|sim OBJ1}" >&2; exit 2 ;;
esac
