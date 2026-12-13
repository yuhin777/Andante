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
# Enable ABC fanout buffering and gate sizing for the selection controller.
printf 'set_driving_cell %s\nset_load 5.0\n' "${DRIVER:-BUF_X1}" > abc.constr

cat > shortlist.ys <<EOF
read_verilog -sv -lib -noassert "$src/record_cim.sv"
write_verilog -noattr -blackboxes record_cim.v
read_verilog -sv -noassert "$src/shortlist.sv"
hierarchy -check -top shortlist
synth -noabc -top shortlist
dfflibmap -liberty "$lib"
abc -liberty "$lib" -constr abc.constr -D 2000
clean
read_liberty -lib -ignore_miss_func "$lib"
check -assert
select -assert-count 1 t:record_cim
stat -liberty "$lib"
write_verilog -noattr shortlist.v
EOF
yosys -ql shortlist.log shortlist.ys
grep -E 'Chip area|Area for cell type' shortlist.log
cat > shortlist.tcl <<EOF
read_liberty "$lib"
read_verilog record_cim.v
read_verilog shortlist.v
link_design shortlist
create_clock -name core -period 2.0 [get_ports clk]
report_checks -path_delay max -from [all_registers -output_pins] -to [all_registers -data_pins] -digits 4
EOF
"$sta" -no_init -exit shortlist.tcl > shortlist.sta 2>&1 || { cat shortlist.sta >&2; exit 1; }
grep -E 'Startpoint:|Endpoint:|slack ' shortlist.sta
grep -q 'slack ' shortlist.sta
if grep -q '^Error:' shortlist.sta; then exit 1; fi
