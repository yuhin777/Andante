#!/usr/bin/env bash
# Run on the RTX 5080. All generated files stay in the caller's output directory.
set -euo pipefail
if [[ $# -lt 1 || $# -gt 2 || ! ${2:-shared} =~ ^(shared|distinct)$ ]]; then
    echo "usage: $0 OUTPUT_DIRECTORY [shared|distinct]" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
ref="$here/../../../vortex/msa"
cross=${CROSS_COMPILE:-riscv64-unknown-elf-}
mkdir -p "$1"
cd "$1"
"${CXX:-c++}" -std=c++17 -O2 -ffp-contract=off -I"$ref" "$here/fixture.cpp" -o fixture
./fixture "${2:-shared}"
"${cross}g++" -std=c++17 -march=rv64imafd_zicsr -mabi=lp64d -mcmodel=medany -mno-relax \
    -msmall-data-limit=0 -O2 -ffp-contract=off -fno-math-errno -fno-exceptions -fno-rtti \
    -nostdlib -Wl,--gc-sections,-T,"$here/msa.ld" -I"$ref" -I"$here/../../include" \
    "$here/start.S" "$here/kernel.cpp" -o kernel.elf
"${cross}objcopy" -O binary -j .text -j .pass --pad-to 0x80008000 kernel.elf code.bin
