#!/usr/bin/env bash
set -euo pipefail
usage() { echo "Usage: build.sh OUT [csa24|csa24x32|csa88|dots3]"; }
if [[ ${1:-} == --help ]]; then usage; exit 0; fi
if (( $# < 1 || $# > 2 )); then usage >&2; exit 2; fi
here=$(cd "$(dirname "$0")" && pwd)
profile=${2:-csa24}
source "$here/../../sim/profile.sh" "$profile"
mkdir -p "$1"
xrt=${XILINX_XRT:-/opt/xilinx/xrt}
"${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra -Werror -pthread \
    -DDOTS3="$DOTS3" -DHISTORY="$HISTORY" -DHEAD_BATCHES="$HEAD_BATCHES" \
    -isystem "$xrt/include" "$here/host.cpp" -L"$xrt/lib" -lxrt_coreutil -luuid -o "$1/board"
