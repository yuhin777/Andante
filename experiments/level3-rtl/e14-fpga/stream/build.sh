#!/usr/bin/env bash
# Compile against one verified E12 input layout. XRT 2.16 on the board host.
set -euo pipefail
[[ $# == 3 && $1 =~ ^(token|fp8|csa)$ && -s $2/layout.h ]] || exit 2
here=$(cd "$(dirname "$0")" && pwd)
fpga="$here/../../../../openbpu4/fpga"
xrt=${XILINX_XRT:-/opt/xilinx/xrt}
out=$3
mkdir "$out"
cp "$fpga/host/host.cpp" "$out/"
patch -F0 -p1 -d "$out" <"$here/host.patch"
csa=0
if [[ $1 == csa ]];then csa=1;fi
c++ -std=c++17 -O2 -Wall -Wextra -Werror -pthread -DCSA="$csa" \
    -I"$fpga/u250" -I"$2" -isystem "$xrt/include" "$out/host.cpp" \
    -L"$xrt/lib" -lxrt_coreutil -luuid -o "$out/board"
for mode in native mixed;do
    "$out/board" "$mode" "$2" --check
done
