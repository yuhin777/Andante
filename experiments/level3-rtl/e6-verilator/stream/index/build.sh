#!/usr/bin/env bash
# Build independent XRT launches for matched DDR publication.
set -euo pipefail
if (( $# < 4 || $# > 6 )); then
    echo 'Usage: build.sh OUT PROFILE HISTORY REQUESTS [auto|unroll4|scalar|ddr] [--ties]' >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
bpu=$(cd "$here/../../../../../openbpu4" && pwd)
common=$bpu/kernels/common
python3 -B "$here/generate.py" "$@"
out=$(cd "$1" && pwd)
python3 -B "$here/selector.py" "$common/topk.S" "$out/topk.S"
"${CXX:-c++}" -std=c++17 -ffp-contract=off -Wall -Wextra -Werror -O3 \
    -I"$out" -I"$bpu/test/kernel/reference" "$here/fixture.cpp" -o "$out/fixture"
"$out/fixture" prepare "$out"
if [[ ${FIXTURE_ONLY:-0} == 1 ]]; then exit 0; fi
cc=${CROSS_COMPILE:-riscv64-unknown-elf-}
assemble() {
    local dst="$out/$1" request=$2
    shift 2
    mkdir -p "$dst"
    "${cc}gcc" -march=rv64imafd_zicsr -mabi=lp64d -mcmodel=medany -mno-relax -nostdlib \
        -nostartfiles -fno-pie -no-pie -static -DREQUEST="$request" -include "$out/layout.h" \
        -Wl,--build-id=none,--no-relax,-T,"$common/kernel.ld" "$@" -o "$dst/kernel.elf"
    "${cc}nm" -n "$dst/kernel.elf" > "$dst/kernel.nm"
    "${cc}objdump" -d "$dst/kernel.elf" > "$dst/kernel.dump"
    "${cc}objcopy" -O binary --pad-to 0x80008000 "$dst/kernel.elf" "$dst/code.bin"
    test "$(wc -c < "$dst/code.bin")" -eq 32768
}
labels=ABCDEFGHIJKLMNOPQRSTUVWXYZ
for ((q=0; q<$4; q++)); do
    label=${labels:q:1}
    assemble "native$label" "$q" "$here/native.S" "$common/producer.S" "$out/topk.S"
    assemble "scan$label" "$q" "$common/scan.S"
done
(cd "$out" && sha256sum *.bin layout.h oracle.h topk.S */code.bin */kernel.nm > SHA256SUMS)
