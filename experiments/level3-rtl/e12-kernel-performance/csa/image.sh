#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:?usage: image.sh OUTPUT HISTORY ROWS CORES native/idx EXTRA_CPP_FLAGS...}
history=$2 rows=$3 cores=$4 mode=$5
shift 5
case "$cores" in 1) lg=0;; 2) lg=1;; 4) lg=2;; *) exit 2;; esac
case "$mode" in native) idx=0;; idx) idx=1;; *) exit 2;; esac
(((rows == 1 || (rows >= cores && rows % cores == 0)) && rows <= 128 && history >= 2047 + rows && history <= 131072))
mkdir -p "$out"
cd "$out"
cc=${CROSS_COMPILE:-riscv64-unknown-elf-}
flags=(-march=rv64imafd_zicsr -mabi=lp64d -mcmodel=medany -mno-relax -nostdlib -nostartfiles)
defs=(-DHISTORY="$history" -DROWS="$rows" -DCORES="$cores" -DCORE_LOG="$lg" -DUSE_IDX="$idx")
for kv in FULL=1 DIRECT=1 REDUCE_WARPS=4 SERIAL_PIPE=0 PREFETCH_IDX=1; do
    if [[ " $* " != *" -D${kv%=*}="* ]]; then defs+=("-D$kv"); fi
done
files=(main attention)
if ((!idx)); then files+=(producer workers topk); fi
objects=()
for f in "${files[@]}"; do
    "${cc}gcc" "${flags[@]}" "${defs[@]}" "$@" -c "$here/$f.S" -o "$f.o"
    objects+=("$f.o")
done
"${cc}gcc" "${flags[@]}" -Wl,--build-id=none,--no-relax,-T,"$here/kernel.ld" \
    "${objects[@]}" -o kernel.elf
"${cc}nm" -n kernel.elf > kernel.nm
"${cc}objdump" -d kernel.elf > kernel.dump
"${cc}objcopy" -O binary --pad-to 0x80008000 kernel.elf code.bin
test "$(wc -c < code.bin)" = 32768
