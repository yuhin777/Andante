#!/usr/bin/env bash
# Run from the repository root with the ORFS sky130ram views accessible.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
views=${1:?usage: check.sh SKY130RAM_PATH OUTPUT_DIR}
out=${2:?missing output directory}
python3 "$here/bind.py" --out "$out"
macros=()
for shape in 64x256 80x64 128x256; do
    name=sky130_sram_1rw1r_${shape}_8
    macros+=("$views/$name/$name.v")
done
sha256sum "${macros[@]}" "$out/bank.sv" "$out/sram_model.sv" "$here/tb_bank.sv"
# Icarus 12 cannot directly slice a dynamically selected packed word.
# Use a width cast in its simulation copy to take the same low bits.
sed "s/data\[row_q\]\[WIDTH-1:0\]/WIDTH'(data[row_q])/" "$out/bank.sv" > "$out/iv_bank.sv"
grep -Fq "WIDTH'(data[row_q])" "$out/iv_bank.sv"
# Original OpenRAM dout1 is overwritten with X using a blocking assignment
# on the consumer edge. A unit wire delay on the test copy avoids that
# simulation race. The macro sources and synthesis binding stay untouched.
sed 's/assign data\[r\]/assign #1 data[r]/' "$out/iv_bank.sv" > "$out/timed_bank.sv"
grep -Fq 'assign #1 data[r]' "$out/timed_bank.sv"
for mode in cycle timed; do
    sources=("$out/sram_model.sv" "$out/iv_bank.sv")
    if [[ $mode == timed ]]; then sources=("${macros[@]}" "$out/timed_bank.sv"); fi
    for dims in 4096x64 512x32 256x128 64x512 512x512 128x128 128x64 17x512 640x51 320x16; do
        log="$out/$mode-$dims.log"
        iverilog -g2012 -s tb_bank -Ptb_bank.WORDS="${dims%x*}" -Ptb_bank.WIDTH="${dims#*x}" \
            -o "$out/bank.vvp" "${sources[@]}" "$here/tb_bank.sv"
        vvp "$out/bank.vvp" > "$log" || { tail -8 "$log"; exit 1; }
        if grep -E 'ERROR:|WARNING:|FATAL:' "$log"; then exit 1; fi
        printf '%s ' "$mode"
        grep '^PASS ' "$log"
        gzip -f "$log"
    done
done
