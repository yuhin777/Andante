#!/usr/bin/env bash
# Run from the repository root with the ORFS sky130ram views accessible.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
views=${1:?usage: check-packed.sh SKY130RAM_PATH OUTPUT_DIR}
out=${2:?missing output directory}
python3 "$here/bind.py" --packed --out "$out"
macros=()
for shape in 80x64 128x256; do
    name=sky130_sram_1rw1r_${shape}_8
    macros+=("$views/$name/$name.v")
done
sha256sum "${macros[@]}" "$out/packed.sv" "$out/sram_model.sv" "$here/tb_packed.sv"
# Icarus 13 resolves $display's mem[] before reaching its declaration.
# If affected, move just that declaration earlier in the test copies.
if ! iverilog -g2012 -tnull "${macros[@]}" > "$out/model-elaboration.log" 2>&1; then
    grep -q 'Unable to bind .*mem\[addr' "$out/model-elaboration.log"
    for i in "${!macros[@]}"; do
        src=${macros[$i]}
        dst=$out/${src##*/}
        decl=$(grep '^reg .* mem \[' "$src")
        awk -v decl="$decl" '/always @\(posedge clk0\)/ {print decl} $0 != decl' "$src" > "$dst"
        cmp <(sort "$src") <(sort "$dst")
        macros[$i]=$dst
    done
    echo "Moved OpenRAM mem declaration before its first display"
fi
# As in check.sh, delay only the test wires connected to the original
# OpenRAM blocking-X model. Cycle model and production adapters have no delays.
sed 's/assign data\[/assign #1 data[/' "$out/packed.sv" > "$out/timed_packed.sv"
test "$(grep -Fc 'assign #1 data[' "$out/timed_packed.sv")" = 2
for mode in cycle timed; do
    sources=("$out/sram_model.sv" "$out/packed.sv")
    if [[ $mode == timed ]]; then sources=("${macros[@]}" "$out/timed_packed.sv"); fi
    iverilog -g2012 -Wall -s tb_packed -o "$out/packed.vvp" "${sources[@]}" "$here/tb_packed.sv"
    log="$out/$mode-packed.log"
    vvp "$out/packed.vvp" > "$log" || { tail -8 "$log"; exit 1; }
    if grep -E 'ERROR:|WARNING:|FATAL:' "$log"; then exit 1; fi
    printf '%s ' "$mode"
    grep '^PASS ' "$log"
    gzip -f "$log"
    for test in 'key:K slot collision' 'pair:candidate collision' 'krange:K read range' \
                'crange:candidate range' 'split:split requires both lanes'; do
        log="$out/$mode-reject-${test%%:*}.log"
        if vvp "$out/packed.vvp" "+reject_${test%%:*}" > "$log" 2>&1; then
            echo "ERROR accepted invalid ${test%%:*} access"
            exit 1
        fi
        grep -Fq "${test#*:}" "$log"
        if grep -q 'WARNING:' "$log"; then exit 1; fi
        echo "PASS $mode rejected ${test#*:}"
    done
done
