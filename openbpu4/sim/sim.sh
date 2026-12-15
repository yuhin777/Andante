#!/usr/bin/env bash
# Same XRT wrapper, native execution resources, and clock for both builds.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../.."
if (( $# < 2 || $# > 3 )); then echo "Usage: sim.sh BUILD 0|1 [PROFILE]" >&2; exit 2; fi
mkdir -p "$1"
export OB4_BUILD=$(cd "$1" && pwd)
fold=${2:?missing configuration}
[[ $fold == 0 || $fold == 1 ]]
if (( $# == 3 )); then source "$here/profile.sh" "$3"; fi
obj="$OB4_BUILD/obj$fold"
defines="-DHISTORY=${HISTORY:-24576} -DHEAD_BATCHES=${HEAD_BATCHES:-2}"
if [[ ${DOTS3:-0} == 1 ]]; then defines=-DDOTS3; fi
openbpu4/tools/prepare-fpu.sh --if-needed
mkdir -p "$obj"
python3 -B "$here/taps.py" "$obj" "$fold"
verilator -I"$here" -I"$obj" --cc --assert -O3 --output-split 20000 --output-split-cfuncs 400 \
    --top-module tb_v2 --Mdir "$obj" "-GENABLE_FOLD=1'b$fold" \
    "$OB4_BUILD/VortexFPU.sv" -f openbpu4/rtl/files.f "$here/tb_v2.sv" \
    --exe "$here/sim.cpp" -CFLAGS "-std=c++17 -march=native -DFOLDED=$fold $defines"
make -C "$obj" -f Vtb_v2.mk -j "${JOBS:-8}" OPT_FAST=-O3 Vtb_v2
