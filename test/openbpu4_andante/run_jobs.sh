#!/usr/bin/env bash
# Build the one-CTA table interpreter. The driver supplies the tables and planes.
set -euo pipefail
if [[ $# != 3 || ! $3 =~ ^(1|2|4)$ ]]; then
    echo "usage: $0 SIM_EXECUTABLE OUTDIR CORES" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
cross=${CROSS_COMPILE:-riscv64-unknown-elf-}
mkdir -p "$2"
"${cross}gcc" -march=rv64ima_zicsr -mabi=lp64 -mno-relax -nostdlib \
    -Wl,-Ttext=0x80000000 "$here/jobs.S" -o "$2/jobs.elf"
"${cross}objcopy" -O binary -j .text --pad-to 0x80008000 "$2/jobs.elf" "$2/code.bin"
args=()
if [[ ${IDX_LONG:-0} == 1 ]]; then args+=(+idx-long); fi
"$1" jobs "$2" "${args[@]}"
