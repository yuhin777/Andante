#!/usr/bin/env bash
# Build a previously staged case. The CPU and RV64 builds are independent.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
repo=$(cd "$here/../../../../.." && pwd)
out=$(cd "$1" && pwd)
part=${2:-all}
case "$part" in
    cpu|program|all) ;;
    *) echo "usage: build.sh CASE [cpu|program|all]" >&2; exit 2 ;;
esac
cd "$out"
if [[ $part != program ]]; then
    for tool in oracle selftest; do
        "${CXX:-g++}" -std=c++17 -O3 -march=native -ffp-contract=off -pthread -I. "$tool.cpp" -o "$tool"
    done
fi
if [[ $part == cpu ]]; then exit 0; fi

common=$repo/openbpu4/kernels/common
prefix=${CROSS_COMPILE:-riscv64-unknown-elf-}
mkdir q1k_src one_serial one_mixed
python3 -B "$here/program.py" layout.h q1k_src
for mode in serial mixed; do
    mixed=0
    if [[ $mode == mixed ]]; then mixed=1; fi
    d=one_$mode
    "${prefix}gcc" -march=rv64imafd_zicsr -mabi=lp64d -mcmodel=medany -mno-relax \
        -nostdlib -nostartfiles -fno-pie -no-pie -static -I"$out/q1k_src" -include "$out/layout.h" \
        -DWORKERS=2 -DCSA_OVERLAP=1 -DCSA_AHEAD=1 -DCSA_EXP8=Q1K_CSA \
        -DNATIVE=0 -DMIXED="$mixed" -Wl,--build-id=none,--no-relax,-T,"$common/kernel.ld" \
        "$here/boot.S" q1k_src/attention.S -o "$d/kernel.elf"
    "${prefix}nm" -n "$d/kernel.elf" >"$d/kernel.nm"
    "${prefix}objdump" -d "$d/kernel.elf" >"$d/kernel.dump"
    "${prefix}objcopy" -O binary --pad-to 0x80008000 "$d/kernel.elf" "$d/code.bin"
    "${prefix}objcopy" -O binary --only-section=.attention "$d/kernel.elf" "$d/main.bin"
    test "$(wc -c < "$d/code.bin")" -eq 32768
    test -s "$d/main.bin"
done
cmp one_serial/main.bin one_mixed/main.bin
python3 -B "$here/audit.py" "$repo" "$out"
python3 -B "$here/issuer.py" "$repo" "$out"
