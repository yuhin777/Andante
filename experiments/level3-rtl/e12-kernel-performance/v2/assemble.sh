#!/usr/bin/env bash
# Paired CSA only. HEAD_BATCHES counts M8 batches, two per resident cohort.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:-}
history=${2:-}
batches=${3:-}
if [[ $# != 3 || ! $history =~ ^(24576|90112)$ || ! $batches =~ ^(2|4|8)$ ]]; then
    echo 'Usage: assemble.sh OUT {24576|90112} {2|4|8}' >&2
    exit 2
fi
mkdir -p "$out"
out=$(cd "$out" && pwd)
cc=${CROSS_COMPILE:-riscv64-unknown-elf-}
# The reference binary remains the default. All five consumer images receive
# the same scheduling options. Only the shared Main reads these defines.
case ${CSA_SCHEDULE:-reference} in
    reference) overlap=0; ahead=0; exp8=0 ;;
    exp8)      overlap=0; ahead=0; exp8=1 ;;
    map)       overlap=0; ahead=1; exp8=0 ;;
    overlap)   overlap=1; ahead=0; exp8=0 ;;
    combined)  overlap=1; ahead=1; exp8=1 ;;
    *) echo "Unknown CSA_SCHEDULE" >&2; exit 2 ;;
esac
case ${CSA_SCORES:-ddr} in
    ddr) local_scores=0 ;;
    smem) local_scores=1
        if ((history != 24576 || batches == 8)); then
            echo "SMEM scores require the 24 Ki CSA H16 or H32 profile" >&2
            exit 2
        fi ;;
    *) echo "Unknown CSA_SCORES" >&2; exit 2 ;;
esac
case ${CSA_HISTOGRAM:-scalar} in
    scalar) hist4=0 ;;
    unroll4) hist4=1
        if ((!local_scores)); then
            echo "Unrolled histogram requires SMEM scores" >&2
            exit 2
        fi ;;
    *) echo "Unknown CSA_HISTOGRAM" >&2; exit 2 ;;
esac
flags=(-march=rv64imafd_zicsr -mabi=lp64d -mcmodel=medany -mno-relax -nostdlib -nostartfiles
       -DHISTORY="$history" -DHEAD_BATCHES="$batches" -DWORKERS=2 -I"$here"
       -DCSA_OVERLAP="$overlap" -DCSA_AHEAD="$ahead" -DCSA_EXP8="$exp8")
# Keep the two-helper producer verbatim except for its layout header and
# post-fence continuation. Fail if the inherited handoff changes.
awk '
    /^#include "layout.h"$/ { ++layouts; next }
    /^[[:space:]]*\.word 0x00e0007b[[:space:]]*$/ {
        ++exits; print "    j csa_worker_ready"; next
    }
    { print }
    END { if (layouts != 1 || exits != 1) exit 1 }
' "$here/../folded/producer.S" > "$out/producer.S"
# Select the resident Top-512 for the diagnostic, the tiled path for 88 Ki.
if ((history == 24576)); then resident=1; else resident=0; fi
build_image() {
    local name=$1 request=$2 native=$3 mixed=$4
    local dir="$out/$name"
    local -a sources=("$here/main.S" "$here/attention.S")
    if ((native)); then
        sources+=("$out/producer.S" "$here/../csa/topk.S")
    fi
    if [[ $name == scan* ]]; then sources=("$here/scan.S"); fi
    mkdir -p "$dir"
    "${cc}gcc" "${flags[@]}" -DREQUEST="$request" -DNATIVE="$native" -DMIXED="$mixed" \
        -DCSA_SMEM_SCORES="$((native * local_scores))" -DCSA_HIST4="$((native * hist4))" \
        -DCSA_TOPK_12K="$resident" -include "$here/layout.h" \
        -Wl,--build-id=none,--no-relax,-T,"$here/../csa/kernel.ld" \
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
