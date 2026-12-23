#!/usr/bin/env bash
# Add three one-command images to a completed stream/csa/build.sh input.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
stream=$(cd "$here/../.." && pwd)
k=$(cd "$stream/../../../.." && pwd)/openbpu4/kernels
out=$(cd "${1:?expected a CSA input directory}" && pwd)
cd "$out"
test -s nativeA/main.bin
test -s topk.S
history=$(awk '$2=="HISTORY" && $1=="#define" {print $3}' layout.h)
producer=$k/common/producer.S
if grep -q '^#define STREAM_RB 1$' layout.h; then
    ((history == 18432 || history == 24576))
    producer=$stream/csa/producer.S
fi
resident=$((history <= 32768))
cc=${CROSS_COMPILE:-riscv64-unknown-elf-}
mkdir one_native one_serial one_mixed
# a7 is free throughout either producer. Address setup is the only change.
python3 -B - "$producer" <<'PY'
from pathlib import Path
import re
import sys
src = Path(sys.argv[1]).read_text()
if re.search(r'\b(a7|x17)\b', src):
    raise ValueError("The producer now uses the request base register")
for reg, offset in [('s2', 'INDEX_K + 1024'), ('t1', 'INDEX_Q'), ('t1', 'INDEX_K')]:
    old = f'li {reg}, (ddr + {offset})'
    if src.count(old) != 1:
        raise ValueError(old)
    src = src.replace(old, f'li {reg}, ({offset})\n    add {reg}, {reg}, a7')
src = src.replace('.equ ddr, (DDR_BASE + REQUEST*REQUEST_BYTES)', '')
if re.search(r'\bddr\b', src):
    raise ValueError("Unexpected static producer address")
Path("one_native/producer.S").write_text(src)
PY
image() {
    local dir=$1 native=$2 mixed=$3
    local -a src=("$here/boot.S" "$k/csa/attention.S")
    if ((native)); then src+=("$dir/producer.S" topk.S); fi
    "${cc}gcc" -march=rv64imafd_zicsr -mabi=lp64d -mcmodel=medany -mno-relax \
        -nostdlib -nostartfiles -fno-pie -no-pie -static -I"$here" -I"$k/csa" \
        -DWORKERS=2 -DCSA_OVERLAP=1 -DCSA_AHEAD=1 -DCSA_EXP8=1 -include "$out/layout.h" \
        -DNATIVE="$native" -DMIXED="$mixed" -DCSA_SMEM_SCORES="$((native*resident))" \
        -DCSA_HIST4="$((native*resident))" -DCSA_TOPK_12K="$resident" \
        -Wl,--build-id=none,--no-relax,-T,"$k/common/kernel.ld" "${src[@]}" -o "$dir/kernel.elf"
    "${cc}nm" -n "$dir/kernel.elf" > "$dir/kernel.nm"
    "${cc}objcopy" -O binary --pad-to 0x80008000 "$dir/kernel.elf" "$dir/code.bin"
    "${cc}objcopy" -O binary --only-section=.attention "$dir/kernel.elf" "$dir/main.bin"
    test "$(wc -c < "$dir/code.bin")" -eq 32768
    cmp nativeA/main.bin "$dir/main.bin"
}
image one_native 1 0
image one_serial 0 0
image one_mixed 0 1
