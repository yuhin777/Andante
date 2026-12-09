#!/usr/bin/env bash
# Run on ICT server 32 by default (fall back to the RTX 5080 server only if ICT server 32 is unreachable, unless another server is specified) after the integrated host regression has built Vkernel_tb.
set -euo pipefail
if [[ $# != 2 ]]; then
    echo "usage: $0 PATH_TO_Vkernel_tb OUTPUT_DIRECTORY" >&2
    exit 2
fi
sim=$(realpath "$1")
mkdir -p "$2"
out=$(realpath "$2")
here=$(cd "$(dirname "$0")" && pwd)
ref="$here/../../vortex/msa"
cross=${CROSS_COMPILE:-riscv64-unknown-elf-}
cd "$out"
"${CXX:-c++}" -std=c++17 -O2 -ffp-contract=off -I"$ref" "$here/fixture.cpp" -o fixture
./fixture > oracle.log
"${cross}g++" -march=rv64imafd_zicsr -mabi=lp64d -mcmodel=medany -mno-relax \
    -msmall-data-limit=0 -O2 -ffp-contract=off -fno-math-errno -fno-exceptions -fno-rtti \
    -nostartfiles -Wl,--gc-sections,-T,"$here/msa.ld" -I"$ref" -I"$here/../include" \
    "$here/start.S" "$here/kernel.cpp" -lm -lc -lgcc -o kernel.elf
"${cross}objcopy" -O binary -j .text -j .pass kernel.elf kernel.text
"${cross}objcopy" -O binary -j .data kernel.elf kernel.data
python3 "$here/make_image.py"
"$sim" +image=kernel.hex +dram=dram.hex +max_cycles=3000000 +trace_dma +trace_phases +msa_trace \
    > backend.log 2> host.log
python3 "$here/check.py" "$out"
