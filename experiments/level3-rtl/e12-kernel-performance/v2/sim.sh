#!/usr/bin/env bash
# Same XRT wrapper, native execution resources, and clock for both builds.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../../.."
mkdir -p "${1:?usage: sim.sh BUILD 0|1}"
export OB4_BUILD=$(cd "$1" && pwd)
fold=${2:?missing configuration}
[[ $fold == 0 || $fold == 1 ]]
obj="$OB4_BUILD/obj$fold"
defines="-DHISTORY=${HISTORY:-24576} -DHEAD_BATCHES=${HEAD_BATCHES:-2}"
if [[ ${DOTS3:-0} == 1 ]]; then defines=-DDOTS3; fi
integration/openbpu4/baseline/prepare-fpu.sh --if-needed
mkdir -p "$obj"
python3 -B "$here/taps.py" "$obj" "$fold"
verilator -I"$here" -I"$obj" --cc --assert -O3 --output-split 20000 --output-split-cfuncs 400 \
    --top-module tb_v2 --Mdir "$obj" "-GENABLE_FOLD=1'b$fold" \
    "$OB4_BUILD/VortexFPU.sv" -f rtl/openbpu4/baseline/files.f "$here/tb_v2.sv" \
    --exe "$here/sim.cpp" -CFLAGS "-std=c++17 -march=native -DFOLDED=$fold $defines"
make -C "$obj" -f Vtb_v2.mk -j "${JOBS:-8}" OPT_FAST=-O3 Vtb_v2
