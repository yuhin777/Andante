#!/usr/bin/env bash
# Add one host image per arm to an existing stream/fp8/build.sh input.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
stream=$(cd "$here/../.." && pwd)
out=$(cd "$1" && pwd)
common=$(cd "$stream/../../../.." && pwd)/openbpu4/kernels/common
test -s "$out/nativeA/main.bin"
test -s "$out/topk.S"
test -s "$out/layout.h"
mkdir "$out/one_native" "$out/one_serial" "$out/one_mixed"
python3 -B "$here/producer.py" "$common/producer.S" "$out/one_native/producer.S"
cc=${CROSS_COMPILE:-riscv64-unknown-elf-}
flags=(-march=rv64imafd_zicsr -mabi=lp64d -mcmodel=medany -mno-relax -nostdlib -nostartfiles
       -fno-pie -no-pie -static -DWORKERS=2 -I"$out" -I"$here" -I"$stream/fp8" -include "$out/layout.h")
for arm in native serial mixed; do
    dir="$out/one_$arm"
    sources=("$here/boot.S" "$stream/fp8/attention.S")
    native=0
    mixed=0
    if [[ $arm == native ]]; then
        native=1
        sources+=("$dir/producer.S" "$out/topk.S")
    elif [[ $arm == mixed ]]; then
        mixed=1
    fi
    "${cc}gcc" "${flags[@]}" -DNATIVE="$native" -DMIXED="$mixed" \
        -Wl,--build-id=none,--no-relax,-T,"$common/kernel.ld" "${sources[@]}" -o "$dir/kernel.elf"
    "${cc}nm" -n "$dir/kernel.elf" > "$dir/kernel.nm"
    "${cc}objcopy" -O binary --pad-to 0x80008000 "$dir/kernel.elf" "$dir/code.bin"
    "${cc}objcopy" -O binary --only-section=.attention "$dir/kernel.elf" "$dir/main.bin"
    test "$(wc -c < "$dir/code.bin")" -eq 32768
    cmp "$out/nativeA/main.bin" "$dir/main.bin"
done
