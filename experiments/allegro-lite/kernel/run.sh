#!/usr/bin/env bash
# run.sh /path/to/virgo-artifact-full /path/to/BF16-simulator built-kernel-directory
set -euo pipefail
src=$(cd "$(dirname "$0")" && pwd)
artifact=$(realpath "$1")
sim=$(realpath "$2")
cd "$3"
elf="$PWD/bf16.elf"
signature=$(mktemp "$PWD/D.XXXXXXXX")
ulimit -s unlimited
if ! "$sim" +permissive +dramsim \
    "+dramsim_ini_dir=$artifact/chipyard/generators/testchipip/src/main/resources/dramsim2_ini" \
    +max-cycles=500000 "+loadmem=$elf" +permissive-off "+signature=$signature" \
    +signature-granularity=4 "$elf" </dev/null >kernel.log 2>&1; then
    tail -20 kernel.log >&2
    exit 1
fi
mv "$signature" D.hex
python3 "$src/tiles.py" linked-operands.bin --compare D.hex
