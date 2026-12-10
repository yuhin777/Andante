#!/usr/bin/env bash
# Build one cluster configuration once and replay any number of IRAM images.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cd "$here/../../../.."
out=${1:?usage: sim.sh OUTPUT CORES IDX}
n=${2:?missing core count}
idx=${3:?missing feature setting}
[[ $n =~ ^(1|2|4)$ && $idx =~ ^(0|1)$ ]]
p=4
l2=262144
if ((n==2)); then p=2; l2=131072; fi
mkdir -p "$out"
export OB4_BUILD=$(cd "$out" && pwd)
integration/openbpu4/baseline/prepare-fpu.sh --if-needed
verilator --cc --assert -O3 --output-split 20000 --output-split-cfuncs 400 \
    --top-module tb_csa --Mdir "$OB4_BUILD/obj" -GNUM_CORES="$n" -GDOT_P="$p" \
    -GL2_BYTES="$l2" "-GENABLE_IDX=1'b$idx" "$OB4_BUILD/VortexFPU.sv" \
    -f rtl/openbpu4/baseline/files.f "$here/tb_csa.sv" \
    --exe "$here/sim.cpp" -CFLAGS "-std=c++17 -march=native -DCORES=$n -DIDX=$idx"
make -C "$OB4_BUILD/obj" -f Vtb_csa.mk -j "${JOBS:-8}" OPT_FAST=-O3 Vtb_csa
