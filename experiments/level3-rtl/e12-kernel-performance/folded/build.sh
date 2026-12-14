#!/usr/bin/env bash
# Build both native schedules and all three launch types of the folded pair.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:?usage: build.sh OUTPUT HISTORY [--index-only]}
history=${2:?missing context length in original tokens}
index=0
workers=${WORKERS:-2}
pack=${OPT_PACK:-1}
sink=${SINK_ONLY:-0}
topk=${OPT_TOPK:-1}
ties=${TIES:-0}
[[ $topk =~ ^[01]$ && $ties =~ ^[01]$ ]]
[[ $workers =~ ^(1|2|4)$ && $pack =~ ^[01]$ && $sink =~ ^[01]$ ]]
if [[ ${3:-} == --index-only ]]; then index=1; elif (($# != 2)); then exit 2; fi
((history >= 2304 && history <= 49152 && history % 256 == 0))
profile=${MATRIX_PROFILE:-}
shape=()
if [[ -n $profile ]]; then
    [[ $profile =~ ^(GLM|CSA|ERNIE|KIMI|MISTRAL)$ && $history =~ ^(8192|16384|32768)$ ]]
    shape=(-DPROFILE_"$profile" -DSCAN_ROWS=16)
    if [[ $profile == KIMI || $profile == MISTRAL || $profile == ERNIE ]]; then
        shape+=(-DCSA_K=2048)
        topk=0
    fi
    if ((index)); then
        shape+=(-DREQUEST_COUNT=1)
    else
        [[ $profile == CSA && ${HEAD_BATCHES:-8} =~ ^(1|8)$ ]]
        shape+=(-DHEAD_BATCHES="${HEAD_BATCHES:-8}")
    fi
fi
mkdir -p "$out"
out=$(cd "$out" && pwd)
[[ -n $profile || ! -e $out/shape ]]
cc=${CROSS_COMPILE:-riscv64-unknown-elf-}
flags=(-march=rv64imafd_zicsr -mabi=lp64d -mcmodel=medany -mno-relax -nostdlib -nostartfiles)
build() {
    local name=$1 request=$2 native=$3 workers=$4 mixed=$5
    local dir="$out/$name"
    local -a sources=("$here/main.S")
    if ((native)); then sources+=("$here/producer.S" "$here/../csa/topk.S"); fi
    if ((index == 0)); then sources+=("$here/attention.S"); fi
    if [[ $name == scan* ]]; then sources=("$here/../short/scan.S"); fi
    mkdir -p "$dir"
    "${cc}gcc" "${flags[@]}" "${shape[@]}" -DHISTORY="$history" -DREQUEST="$request" -DNATIVE="$native" \
        -DWORKERS="$workers" -DMIXED="$mixed" -DINDEX_ONLY="$index" -DOPT_PACK="$pack" \
        -DCSA_TOPK_12K="$topk" -DIMAGE_BASE="$((0x100000000 + request*0x1000000))" \
        -Wl,--build-id=none,--no-relax,-T,"$here/../csa/kernel.ld" \
        "${sources[@]}" -o "$dir/kernel.elf"
    "${cc}nm" -n "$dir/kernel.elf" > "$dir/kernel.nm"
    "${cc}objdump" -d "$dir/kernel.elf" > "$dir/kernel.dump"
    "${cc}objcopy" -O binary --pad-to 0x80008000 "$dir/kernel.elf" "$dir/code.bin"
    test "$(wc -c < "$dir/code.bin")" -eq 32768
}
for n in 0 1; do
    label=A
    if ((n)); then label=B; fi
    build scan"$label" "$n" 0 0 0
    build native"$label" "$n" 1 "$workers" 0
    build single"$label" "$n" 1 0 0
    if ((!index)); then build attend"$label" "$n" 0 0 0; fi
done
if ((!index)); then build mixed 0 0 0 1; fi
"${CXX:-c++}" -std=c++17 "${shape[@]}" -DSINK_ONLY="$sink" -DTIES="$ties" -Wall -Wextra -Werror -O3 -ffp-contract=off "$here/fixture.cpp" -o "$out/fixture"
"$out/fixture" prepare "$out" "$history"
