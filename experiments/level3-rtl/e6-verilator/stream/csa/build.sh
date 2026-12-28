#!/usr/bin/env bash
# R-B has two local planes at fixed offsets. At 18 Ki they are disjoint
# from both K slots. At 24 Ki the overlapping tail has a dedicated schedule.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$1"; out=$(cd "$1" && pwd)
[[ $2 == csa ]]
history=$3 requests=$4 heads=$5
((requests >= 1 && requests <= 26 && (heads == 16 || heads == 32 || heads == 64)))
((history == 90112 || (history >= 2304 && history <= 32768 && history%256 == 0) || history >= 131072))
board=${OB4_BOARD:-0}
[[ $board == 0 || $board == 1 ]]
k=$PWD/openbpu4/kernels
s=$PWD/openbpu4/sim
ref=$PWD/openbpu4/test/kernel/reference
mkdir -p "$out"
cd "$out"
use_rb=0
if ((history==24576 || history==18432)) && [[ ${CSA_VARIANT:-rb} == rb ]]; then use_rb=1; fi
local_scores=$((history<=32768))
{
    echo "#define HISTORY $history"
    echo "#define HEAD_BATCHES $((heads/8))"
    if ((use_rb)); then echo '#define STREAM_RB 1'; fi
    if ((history >= 131072)); then
        python3 -B "$here/long.py" "$k/csa/layout.h" "$history" "$requests"
    else
        cat "$k/csa/layout.h"
    fi | sed -e "s/^#define REQUEST_COUNT .*/#define REQUEST_COUNT $requests/" \
        -e 's/HISTORY == 24576/HISTORY <= 32768/'
} >layout.h
cp "$ref"/{consumer_ref,k32_ref,attention_ref}.h .
if ((use_rb)); then patch -F0 -p1 < "$here/reuse.patch"; fi
# Board verification consumes input.bin and the compact per-request oracles.
# Skip only simulation traces and duplicate request image files in this mode.
sed -e 's@#include "../kernels/csa/layout.h"@#include "layout.h"@' \
    -e 's@../test/kernel/reference/@@g' \
    -e 's/requests == 2/requests >= 1 \&\& requests <= 26/' \
    -e 's/length == 24576 \&\& HEAD_BATCHES != 8/length <= 32768/' \
    -e 's/(req\*(GLOBAL_PAGES\/2 + 1))/((req*(GLOBAL_PAGES\/2 + 1)) \& (GLOBAL_PAGES-1))/' \
    -e 's/size = REQUEST_COUNT \* REQUEST_BYTES/size = size_t(REQUEST_COUNT) * REQUEST_BYTES/' \
    -e "s/core.main.open(dir, \"main_expected\"/if (!$board) &/" \
    -e "s/core.masses.open(dir, \"masses_expected\"/if (!$board) &/" \
    -e "s|save(dir+\"/input\"+suffix|if (!$board) &|" \
    -e 's/ A+B rows=/ rows=/' "$s/fixture.cpp" > fixture.cpp
"${CXX:-c++}" -std=c++17 -O3 -ffp-contract=off -I"$ref" fixture.cpp -o oracle
cat >fixture <<'WRAP'
#!/usr/bin/env bash
set -euo pipefail
[[ $1 == check && $4 =~ ^(native|mixed|serial)$ ]]
mode=$4
history=$(awk '$1=="#define" && $2=="HISTORY" {print $3}' "$2/layout.h")
if [[ $mode == native ]] && ((history <= 32768)); then mode=resident; fi
exec "$2/oracle" check "$3" "$history" "$mode"
WRAP
chmod +x fixture
./oracle prepare . "$history"
if [[ ${FIXTURE_ONLY:-0} == 1 ]]; then exit 0; fi
cc=${CROSS_COMPILE:-riscv64-unknown-elf-}
python3 "$here/../index/selector.py" "$k/common/topk.S" topk.S
sed 's/(DDR_BASE + REQUEST_BYTES)/(DDR_BASE + (REQUEST+1)*REQUEST_BYTES)/' "$k/csa/main.S" > boot.S
flags=(-march=rv64imafd_zicsr -mabi=lp64d -mcmodel=medany -mno-relax -nostdlib -nostartfiles -fno-pie -no-pie -static
       -DWORKERS=2 -I"$k/csa" -DCSA_OVERLAP=1 -DCSA_AHEAD=1 -DCSA_EXP8=1 -include "$out/layout.h")
image() {
    local dir=$1 req=$2 native=$3 mixed=$4
    local -a src=(boot.S "$k/csa/attention.S")
    if ((native)); then
        if ((use_rb)); then
            src=("$here/boot.S" "$k/csa/attention.S" "$here/producer.S" topk.S)
        else
            src+=("$k/common/producer.S" topk.S)
        fi
    fi
    if [[ $dir == scan* ]]; then src=("$k/common/scan.S"); fi
    mkdir "$dir"
    "${cc}gcc" "${flags[@]}" -DREQUEST="$req" -DNATIVE="$native" -DMIXED="$mixed" \
        -DCSA_SMEM_SCORES="$((native*local_scores))" -DCSA_HIST4="$((native*local_scores))" \
        -DCSA_TOPK_12K="$local_scores" -Wl,--build-id=none,--no-relax,-T,"$k/common/kernel.ld" \
        "${src[@]}" -o "$dir/kernel.elf"
    "${cc}nm" -n "$dir/kernel.elf" > "$dir/kernel.nm"
    "${cc}objcopy" -O binary --pad-to 0x80008000 "$dir/kernel.elf" "$dir/code.bin"
    test "$(wc -c < "$dir/code.bin")" -eq 32768
    if [[ $dir != scan* ]]; then
        "${cc}objcopy" -O binary --only-section=.attention "$dir/kernel.elf" "$dir/main.bin"
        test -s "$dir/main.bin"
        cmp nativeA/main.bin "$dir/main.bin"
    fi
}
alphabet=ABCDEFGHIJKLMNOPQRSTUVWXYZ
for ((j=0; j<requests; ++j)); do
    label=${alphabet:j:1}
    image native"$label" "$j" 1 0
    image scan"$label" "$j" 0 0
    image attend"$label" "$j" 0 0
    if ((j+1 < requests)); then image mixed"$label" "$j" 0 1; fi
done
