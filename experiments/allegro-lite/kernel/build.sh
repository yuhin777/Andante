#!/usr/bin/env bash
# build.sh /path/to/virgo-artifact-full output-directory
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
toolchain=$(realpath "$1")/toolchain/vortex-toolchain-prebuilt/riscv-gnu-toolchain/bin/riscv32-unknown-elf
mkdir -p "$2"
cd "$2"
python3 "$src/tiles.py" operands.bin
"${toolchain}-gcc" -O2 -std=c11 -march=rv32imaf_zicsr -mabi=ilp32f \
    -ffreestanding -nostdlib -msmall-data-limit=0 -Wl,--no-relax,-T,"$src/kernel.ld" \
    "$src/start.S" "$src/tile.c" -o bf16.elf
"${toolchain}-objcopy" --dump-section .operands=linked-operands.bin bf16.elf checked.elf
cmp operands.bin linked-operands.bin
rm checked.elf
