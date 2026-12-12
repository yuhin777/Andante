#!/usr/bin/env bash
# Map only the controller and datapath outside four single-port memory banks.
set -euo pipefail
if [[ $# != 1 ]]; then
    echo "Usage: LIBERTY=/path/to/cells.lib bash map.sh OUTPUT_DIRECTORY" >&2
    exit 2
fi
src=$(cd "$(dirname "$0")" && pwd)
lib=${LIBERTY:-/OpenROAD-flow-scripts/flow/platforms/nangate45/lib/NangateOpenCellLibrary_typical.lib}
[[ -r "$lib" ]] || { echo "Set LIBERTY to a readable cell library" >&2; exit 2; }
lib=$(realpath "$lib")
mkdir -p "$1"
cd "$1"
yosys -V
sha256sum "$lib"

for mode in cam sram; do
    if [[ "$mode" == cam ]]; then
        use_cam=1
        bank=match_bank
    else
        use_cam=0
        bank=rank_bank
    fi
    cat > "$mode.ys" <<EOF
read_verilog -sv -lib -noassert "$src/match_bank.sv" "$src/rank_bank.sv"
read_verilog -sv -noassert "$src/radix_match.sv"
chparam -set USE_CAM $use_cam radix_match
hierarchy -check -top radix_match
synth -noabc -top radix_match
dfflibmap -liberty "$lib"
abc -liberty "$lib"
clean
read_liberty -lib -ignore_miss_func "$lib"
check -assert
select -assert-count 4 t:$bank
stat -liberty "$lib"
write_verilog -noattr $mode.v
EOF
    yosys -ql "$mode.log" "$mode.ys"
    echo "$mode logic only, excluding four $bank macros"
    grep -E 'Chip area|Area for cell type' "$mode.log"
done
