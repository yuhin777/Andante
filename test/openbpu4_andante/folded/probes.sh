#!/usr/bin/env bash
# Run after building obj0 and obj1 with E12 folded/sim.sh.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
src=$here/../../../experiments/level3-rtl/e12-kernel-performance/folded
build=${1:?usage: probes.sh BUILD}
inputs="$build/probes"
"$src/build.sh" "$inputs" 2304 --index-only
dir="$inputs/multi"
mkdir -p "$dir"
cc=${CROSS_COMPILE:-riscv64-unknown-elf-}
"${cc}gcc" -march=rv64imafd_zicsr -mabi=lp64d -mcmodel=medany -mno-relax -nostdlib -nostartfiles \
    -Wl,--build-id=none,--no-relax,-T,"$src/../csa/kernel.ld" "$here/multi.S" -o "$dir/kernel.elf"
"${cc}objcopy" -O binary --pad-to 0x80008000 "$dir/kernel.elf" "$dir/code.bin"
for i in 0 1; do
    "$build/obj$i/Vtb_folded" "$inputs" "$build/check$i" faults index 2000000
done
