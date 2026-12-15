#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 1 ]]; then
    echo "usage: $0 OUTPUT_DIRECTORY" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
cross=${CROSS_COMPILE:-riscv64-unknown-elf-}
mkdir -p "$1"
cd "$1"
"${cross}gcc" -march=rv64imafd_zicsr -mabi=lp64d -mno-relax -nostdlib \
    -Wl,--build-id=none,-Ttext=0x80000000 -o smoke.elf "$here/smoke.S"
"${cross}objcopy" -O binary -j .text --pad-to 0x80008000 smoke.elf code.bin
test "$(wc -c < code.bin)" -eq 32768
python3 "$here/check.py" . --init
