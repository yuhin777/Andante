#!/usr/bin/env bash
set -euo pipefail
usage() {
    echo "Usage: $0 OUT [csa24|csa24x32|csa88|dots3]"
    echo "       $0 OUT --stream {csa|token|fp8} INPUT"
    echo "Set OB4_ONE=1 to validate a single-command stream bundle."
}
if [[ ${1:-} == --help ]]; then usage; exit 0; fi
here=$(cd "$(dirname "$0")" && pwd)
if [[ $# == 4 && $2 == --stream && $3 =~ ^(csa|token|fp8)$ && -s $4/layout.h ]]; then
    csa=0
    if [[ $3 == csa ]]; then csa=1; fi
    flags=(-DOB4_STREAM -DCSA="$csa" -I"$4")
elif (( $# == 1 || $# == 2 )); then
    source "$here/../../sim/profile.sh" "${2:-csa24}"
    flags=(-DDOTS3="$DOTS3" -DHISTORY="$HISTORY" -DHEAD_BATCHES="$HEAD_BATCHES")
else
    usage >&2; exit 2
fi
mkdir -p "$1"
xrt=${XILINX_XRT:-/opt/xilinx/xrt}
"${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra -Werror -pthread "${flags[@]}" \
    -isystem "$xrt/include" "$here/host.cpp" -L"$xrt/lib" -lxrt_coreutil -luuid -o "$1/board"
if [[ $# == 4 ]]; then
    for mode in native mixed; do "$1/board" "$mode" "$4" --check; done
fi
