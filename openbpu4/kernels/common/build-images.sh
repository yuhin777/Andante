#!/usr/bin/env bash
# Source from a paired profile. Only the Native producer can use local scores.
build_images() {
    local here=$1 out=$2 local_scores=$3 hist4=$4
    shift 4
    mkdir -p "$out"
    out=$(cd "$out" && pwd)
    local cc=${CROSS_COMPILE:-riscv64-unknown-elf-}
    local -a flags=(-march=rv64imafd_zicsr -mabi=lp64d -mcmodel=medany -mno-relax
                    -nostdlib -nostartfiles -fno-pie -no-pie -static -DWORKERS=2 "$@" -include "$here/layout.h")
    local request label
    for request in 0 1; do
        label=A
        if ((request)); then label=B; fi
        build_image native"$label" "$request" 1 0
        build_image attend"$label" "$request" 0 0
        build_image scan"$label" "$request" 0 0
    done
    build_image mixed 0 0 1
}

# Use the same profile, linker, output checks and Main comparison for every image.
build_image() {
    local name=$1 request=$2 native=$3 mixed=$4
    local dir="$out/$name"
    local -a sources=("$here/main.S" "$here/attention.S")
    if ((native)); then
        sources+=("$here/../common/producer.S" "$here/../common/topk.S")
    fi
    if [[ $name == scan* ]]; then sources=("$here/../common/scan.S"); fi
    mkdir -p "$dir"
    "${cc}gcc" "${flags[@]}" -DREQUEST="$request" -DNATIVE="$native" -DMIXED="$mixed" \
        -DCSA_SMEM_SCORES="$((native * local_scores))" -DCSA_HIST4="$((native * hist4))" \
        -Wl,--build-id=none,--no-relax,-T,"$here/../common/kernel.ld" \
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
