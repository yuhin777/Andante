#!/usr/bin/env bash
# Paired E12 FP8-KV profiles, from prepared synthetic Q, K, KV and weights.
set -euo pipefail
if [[ $# != 5 ]]; then
    echo "Usage: build.sh OUT glm|mistral|axk2 HISTORY REQUESTS ACTIVE_HEADS" >&2
    exit 2
fi
here=$(cd "$(dirname "$0")" && pwd)
root=$(cd "$here/../../../../.." && pwd)
mkdir -p "$1"
out=$(cd "$1" && pwd)
python3 -B "$here/generate.py" "$out" "$2" "$3" "$4" "$5"
cxx=${CXX:-c++}
"$cxx" -O3 -ffp-contract=off -pthread -std=c++17 -I"$out" -I"$here" -I"$root/openbpu4" \
    "$out/fixture.cpp" -o "$out/fixture"
"$out/fixture" selftest
"$out/fixture" prepare "$out"
python3 -B "$here/../index/selector.py" "$root/openbpu4/kernels/common/topk.S" "$out/topk.S"
cc=${CROSS_COMPILE:-riscv64-unknown-elf-}
common=$root/openbpu4/kernels/common
flags=(-march=rv64imafd_zicsr -mabi=lp64d -mcmodel=medany -mno-relax -nostdlib -nostartfiles -fno-pie -no-pie -static
       -DWORKERS=2 -I"$out" -I"$here" -include "$out/layout.h")
build_image() {
    local name=$1 request=$2 native=$3 mixed=$4
    local dir="$out/$name"
    local -a sources=("$out/main.S" "$here/attention.S")
    if ((native)); then sources+=("$common/producer.S" "$out/topk.S"); fi
    if [[ $name == scan* ]]; then sources=("$common/scan.S"); fi
    mkdir -p "$dir"
    "${cc}gcc" "${flags[@]}" -DREQUEST="$request" -DNATIVE="$native" -DMIXED="$mixed" \
        -Wl,--build-id=none,--no-relax,-T,"$common/kernel.ld" \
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
letters=ABCDEFGHIJKLMNOPQRSTUVWXYZ
for ((j=0;j<$4;j++)); do
    label=${letters:j:1}
    build_image native"$label" "$j" 1 0
    build_image attend"$label" "$j" 0 0
    build_image scan"$label" "$j" 0 0
    if ((j+1<$4)); then build_image mixed"$label" "$j" 0 1; fi
done
python3 -B "$here/check_issuer_fp8.py" "$out" "$2" "$5"
(cd "$out" && sha256sum input.bin expected/*.bin */code.bin */main.bin layout.h fixture > SHA256SUMS)
