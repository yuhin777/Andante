#!/usr/bin/env bash
# All generated files stay in the caller's output directory.
set -euo pipefail
if [[ $# -lt 1 || $# -gt 3 || ! ${2:-shared} =~ ^(shared|distinct)$ ||
      ( $# -eq 3 && $3 != idx ) ]]; then
    echo "usage: $0 OUTPUT_DIRECTORY [shared|distinct [idx]]" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
ref="$here/../../../vortex/msa"
cross=${CROSS_COMPILE:-riscv64-unknown-elf-}
mkdir -p "$1"
cd "$1"
"${CXX:-c++}" -std=c++17 -O2 -ffp-contract=off -I"$ref" "$here/fixture.cpp" -o fixture
./fixture "${2:-shared}"
"${CXX:-c++}" -std=c++17 -O2 -ffp-contract=off -I"$ref" "$here/ideal.cpp" -o ideal
./ideal "${2:-shared}"
flags=()
if [[ ${3:-} == idx ]]; then flags+=(-DM3_IDX); fi
"${cross}g++" -std=c++17 -march=rv64imafd_zicsr -mabi=lp64d -mcmodel=medany -mno-relax \
    -msmall-data-limit=0 -O2 -ffp-contract=off -fno-math-errno -fno-exceptions -fno-rtti \
    -nostdlib -Wl,--gc-sections,-T,"$here/msa.ld" -I"$ref" -I"$here/../../include" \
    -fstack-usage "${flags[@]}" "$here/start.S" "$here/kernel.cpp" -o kernel.elf
# The freestanding kernel has no recursion or external calls. Summing every
# emitted frame bounds all call chains, including any out-of-line helpers.
awk -F '\t' '
    $3 != "static" { print "Unknown stack use:", $0; exit 1 }
    /kernel_main/ { found = 1 }
    { total += $2 }
    END {
        printf "M3 lane stack upper bound: %d / 2048 bytes\n", total
        if (!found || total > 2048) exit 1
    }' *kernel.su
"${cross}objcopy" -O binary -j .text -j .pass --pad-to 0x80008000 kernel.elf code.bin
