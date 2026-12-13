#!/usr/bin/env bash
# Build only the index-only launches. The legacy CSA image cannot execute them.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
dir=${1:?usage: build-scans.sh EMITTED_DIRECTORY}
cc=${CROSS_COMPILE:-riscv64-unknown-elf-}
images=$(python3 -c 'import json, sys
images = json.load(open(sys.argv[1]))["images"]
if list(images) != list("ABCDEFGH"[:len(images)]) or len(images) not in (1, 2, 4, 8):
    raise ValueError("invalid request set")
for label, image in images.items():
    print(label, hex(image["base"]))' "$dir/plan.json")
while read -r label base; do
    out="$dir/$label.scan"
    "${cc}gcc" -march=rv64imafd_zicsr -mabi=lp64d -mcmodel=medany -mno-relax \
        -nostdlib -nostartfiles -Wl,--build-id=none,--no-relax,-T,"$here/../csa/kernel.ld" \
        -DIMAGE_BASE="$base" "$here/scan.S" -o "$out.elf"
    "${cc}objcopy" -O binary --pad-to 0x80008000 "$out.elf" "$out.bin"
    test "$(wc -c < "$out.bin")" -eq 32768
done <<< "$images"
