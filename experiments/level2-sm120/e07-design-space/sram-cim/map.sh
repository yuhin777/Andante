#!/usr/bin/env bash
# Map only the controller and datapath outside one single-port memory bank.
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
sta=${STA:-/OpenROAD-flow-scripts/tools/install/OpenROAD/bin/sta}
"$sta" -version
sha256sum "$lib"
# Enable ABC fanout buffering and gate sizing in both builds.
printf 'set_driving_cell %s\nset_load 5.0\n' "${DRIVER:-BUF_X1}" > abc.constr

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
write_verilog -noattr -blackboxes $mode-bank.v
read_verilog -sv -noassert "$src/radix_match.sv"
chparam -set USE_CAM $use_cam radix_match
hierarchy -check -top radix_match
synth -noabc -top radix_match
dfflibmap -liberty "$lib"
abc -liberty "$lib" -constr abc.constr -D 1000
clean
read_liberty -lib -ignore_miss_func "$lib"
check -assert
select -assert-count 1 t:$bank
stat -liberty "$lib"
write_verilog -noattr $mode.v
EOF
    yosys -ql "$mode.log" "$mode.ys"
    echo "$mode logic only, excluding one $bank macro"
    grep -E 'Chip area|Area for cell type' "$mode.log"
    # Keep only the port declaration of the absent macro. No timing or loads
    # are assigned to its pins. Compare internal register paths in isolation.
    cat > "$mode.tcl" <<EOF
read_liberty "$lib"
read_verilog $mode-bank.v
read_verilog $mode.v
link_design radix_match
create_clock -name core -period 1.0 [get_ports clk]
report_checks -path_delay max -from [all_registers -output_pins] -to [all_registers -data_pins] -digits 4
EOF
    "$sta" -no_init -exit "$mode.tcl" > "$mode.sta" 2>&1 || { cat "$mode.sta" >&2; exit 1; }
    grep -E 'Startpoint:|Endpoint:|slack ' "$mode.sta"
    grep -q 'slack ' "$mode.sta"
    if grep -q '^Error:' "$mode.sta"; then exit 1; fi
done
