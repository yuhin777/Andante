#!/usr/bin/env bash
# Reuse the E12 Verilated model for protocol checks or build against XRT.
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
out=${1:?usage: build.sh NEW_DIRECTORY [E12_BUILD]}
mkdir "$out"
out=$(cd "$out" && pwd)
cc=${CROSS_COMPILE:-riscv64-unknown-elf-}
for tiles in 1 8; do
    "${cc}gcc" -march=rv64imafd_zicsr -mabi=lp64d -mcmodel=medany -mno-relax \
        -nostdlib -nostartfiles -DTILES=$tiles -Wl,--build-id=none,--no-relax,-T,"$src/../../e12-kernel-performance/csa/kernel.ld" \
        "$src/submit.S" -o "$out/submit$tiles.elf"
    "${cc}objcopy" -O binary --pad-to 0x80008000 "$out/submit$tiles.elf" "$out/submit$tiles.bin"
    test "$(wc -c < "$out/submit$tiles.bin")" -eq 32768
done
cxx=( "${CXX:-c++}" -std=c++17 -O2 -Wall -Wextra -Werror "$src/host.cpp" -pthread )
if [[ $# == 2 ]]; then
    root=${VERILATOR_ROOT:-$(verilator -getenv VERILATOR_ROOT)}
    for fold in 0 1; do
        obj="$2/obj$fold"
        "${cxx[@]}" -DPIN_TEST -I"$obj" -isystem "$root/include" -isystem "$root/include/vltstd" \
            "$obj"/{Vtb_folded__ALL.a,verilated.o,verilated_threads.o} -latomic -o "$out/pins$fold"
    done
else
    xrt=${XILINX_XRT:-/opt/xilinx/xrt}
    "${cxx[@]}" -isystem "$xrt/include" -L"$xrt/lib" -lxrt_coreutil -luuid -o "$out/board"
fi
(cd "$out" && sha256sum submit*.bin)
