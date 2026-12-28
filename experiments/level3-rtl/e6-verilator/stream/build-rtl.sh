#!/usr/bin/env bash
# Compile once per hardware arm. Link a separate host for each workload layout.
set -euo pipefail
out=$(realpath -m "$1")
mkdir -p "$out"
sim=$PWD/openbpu4/sim
verilator --version
g++ --version
sha256sum "$out/VortexFPU.sv"
for arm in 0 1; do
    obj=$out/obj$arm
    mkdir -p "$obj"
    python3 -B "$sim/taps.py" "$obj" "$arm"
    # Only the six SMEM probes are needed for the local-score checker.
    grep -E 'u_smem_fabric.write_(byte_mask|addr|data)' "$obj/tap_bind.inc" > "$obj/score.inc"
    mv "$obj/score.inc" "$obj/tap_bind.inc"
    sed -E 's@.*\&d\.(observed_[0-9]+).*@\1@' "$obj"/tap_bind.inc > "$obj/taps"
    grep -wFf "$obj/taps" "$obj/tap_ports.svh" > "$obj/p"
    grep -wFf "$obj/taps" "$obj/tap_wires.svh" > "$obj/w"
    mv "$obj/p" "$obj/tap_ports.svh"
    mv "$obj/w" "$obj/tap_wires.svh"
    test "$(wc -l < "$obj/tap_ports.svh")" = 6
    verilator -I"$sim" -I"$obj" --cc --assert -O3 --output-split 20000 --output-split-cfuncs 400 \
        --top-module tb_v2 --Mdir "$obj" "-GENABLE_FOLD=1'b$arm" \
        "$out/VortexFPU.sv" -f openbpu4/rtl/files.f "$sim/tb_v2.sv" -CFLAGS "-std=c++17 -march=native"
    make -C "$obj" -f Vtb_v2.mk -j "${JOBS:-6}" OPT_FAST=-O3 Vtb_v2__ALL.a verilated.o verilated_threads.o
    sha256sum "$obj"/{Vtb_v2__ALL.a,verilated.o,verilated_threads.o}
done
