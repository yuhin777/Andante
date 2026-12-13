#!/usr/bin/env bash
# Inside ORFS with the netlist and top emitted by map.sh in the working directory.
set -euo pipefail
flow=/OpenROAD-flow-scripts/flow
export RUN_HOME=$PWD
export DESIGN_NAME=$(cat top)
export HOME=$PWD/home
mkdir -p "$HOME" physical
if [[ -f layout.v.gz ]]; then
    gzip -dc layout.v.gz >input.v
else
    gzip -dc netlist.v.gz >mapped.v
    sha256sum mapped.v
    # Avoid routing Verilog constants as signal nets. Provide real tie cells
    # before OpenROAD imports the design, including for macro control pins.
    tools=/OpenROAD-flow-scripts/tools/install/yosys
    "$tools/bin/yosys" -Q -p "
    read_liberty -lib -ignore_miss_func $flow/platforms/sky130hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib
    read_verilog mapped.v
    hierarchy -top $DESIGN_NAME
    hilomap -hicell sky130_fd_sc_hd__conb_1 HI -locell sky130_fd_sc_hd__conb_1 LO
    insbuf -buf sky130_fd_sc_hd__buf_4 A X
    write_verilog -noattr -noexpr -nodec -simple-lhs input.v
    " >tie.log || { tail -40 tie.log; exit 1; }
fi
sha256sum input.v
export NUM_CORES=$(nproc)
export PLATFORM=sky130hd
if [[ $DESIGN_NAME != openbpu4_fold_ctrl ]]; then
    python3 obstacles.py abstract "$flow"/platforms/sky130ram/*/*.lef
fi
cat >pdn.tcl <<'TCL'
add_global_connection -net VDD -inst_pattern {.*} -pin_pattern {^vdd$} -power
add_global_connection -net VSS -inst_pattern {.*} -pin_pattern {^gnd$} -ground
source $::env(PLATFORM_DIR)/pdn.tcl
foreach grid {CORE_macro_grid_1 CORE_macro_grid_2} {
    add_pdn_stripe -grid $grid -layer met4 -width 1.6 -pitch 27.14 -offset 13.57
    add_pdn_connect -grid $grid -layers {met3 met4}
}
TCL
cat >design.mk <<'MK'
export PLATFORM = sky130hd
export SYNTH_NETLIST_FILES = $(RUN_HOME)/input.v
export SDC_FILE = $(RUN_HOME)/constraints.sdc
export PDN_TCL = $(RUN_HOME)/pdn.tcl
export PLACE_DENSITY = 0.60
ifeq ($(DESIGN_NAME),openbpu4_cluster_top)
export PLACE_DENSITY = 0.40
export GLOBAL_PLACEMENT_ARGS = -bin_grid_count 1024
endif
export TNS_END_PERCENT = 100
ifeq ($(DESIGN_NAME),openbpu4_fold_ctrl)
# Descriptor ingress and response pins set the perimeter of this isolated test.
export DIE_AREA = 0 0 660 660
export CORE_AREA = 10 10 650 650
else
export CORE_UTILIZATION = 42
export ADDITIONAL_LIBS = $(wildcard $(FLOW_HOME)/platforms/sky130ram/*/*_TT_*.lib)
export ADDITIONAL_LEFS = $(wildcard $(RUN_HOME)/abstract/*.lef)
export ADDITIONAL_GDS = $(wildcard $(FLOW_HOME)/platforms/sky130ram/*/*.gds)
endif
MK
make -C "$flow" DESIGN_CONFIG="$PWD/design.mk" WORK_HOME="$PWD/physical" \
    DESIGN_NAME="$DESIGN_NAME" NUM_CORES="$NUM_CORES" "${1:-finish}"
