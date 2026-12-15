#!/usr/bin/env bash
# Assemble every launch before freezing the paired input and oracle.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:?usage: build.sh OUTPUT [--assembly-only]}
mkdir -p "$out"
out=$(cd "$out" && pwd)
cc=${CROSS_COMPILE:-riscv64-unknown-elf-}
flags=(-march=rv64imafd_zicsr -mabi=lp64d -mcmodel=medany -mno-relax -nostdlib -nostartfiles
       -DCSA_K=2048 -DCSA_TOPK_12K=0 -DWORKERS=2 -I"$out" -include "$here/layout.h")
# Same two-helper producer handoff and scalar polynomials as V2 CSA.
awk '
    /^#include "layout.h"$/ { ++layouts; next }
    /^[[:space:]]*\.word 0x00e0007b[[:space:]]*$/ {
        ++exits; print "    j csa_worker_ready"; next
    }
    { print }
    END { if (layouts != 1 || exits != 1) exit 1 }
' "$here/../../folded/producer.S" > "$out/producer.S"
sed -n '/^\.macro /,/^\.endm/p' "$here/../scalar.inc" > "$out/common.inc"
build_image() {
    local name=$1 request=$2 native=$3 mixed=$4
    local dir="$out/$name"
    local -a sources=("$here/main.S" "$here/attention.S")
    if ((native)); then
        sources+=("$out/producer.S" "$here/../../csa/topk.S")
    fi
    if [[ $name == scan* ]]; then sources=("$here/../scan.S"); fi
    mkdir -p "$dir"
    "${cc}gcc" "${flags[@]}" -DREQUEST="$request" -DNATIVE="$native" -DMIXED="$mixed" \
        -Wl,--build-id=none,--no-relax,-T,"$here/../../csa/kernel.ld" \
        "${sources[@]}" -o "$dir/kernel.elf"
    "${cc}nm" -n "$dir/kernel.elf" > "$dir/kernel.nm"
    "${cc}objdump" -d "$dir/kernel.elf" > "$dir/kernel.dump"
    "${cc}objcopy" -O binary --pad-to 0x80008000 "$dir/kernel.elf" "$dir/code.bin"
    test "$(wc -c < "$dir/code.bin")" -eq 32768
    if [[ $name != scan* ]]; then
        "${cc}objcopy" -O binary --only-section=.attention "$dir/kernel.elf" "$dir/main.bin"
        test -s "$dir/main.bin"
        cmp "$out/nativeA/main.bin" "$dir/main.bin"
    fi
}
for request in 0 1; do
    label=A
    if ((request)); then label=B; fi
    build_image native"$label" "$request" 1 0
    build_image attend"$label" "$request" 0 0
    build_image scan"$label" "$request" 0 0
done
build_image mixed 0 0 1
python3 -B "$here/check_commands.py" "$out"
if [[ ${2:-} == --assembly-only ]]; then exit 0; fi
"${CXX:-c++}" -std=c++17 -ffp-contract=off -Wall -Wextra -Werror -O3 \
    "$here/fixture.cpp" -o "$out/fixture"
"$out/fixture" prepare "$out"
(
    cd "$out"
    sha256sum input.bin expected/* *.S *.inc */code.bin */kernel.nm */main.bin > SHA256SUMS
)
