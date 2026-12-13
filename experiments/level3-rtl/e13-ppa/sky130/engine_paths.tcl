set platform /OpenROAD-flow-scripts/flow/platforms
read_liberty $platform/sky130hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib
foreach lib [lsort [glob $platform/sky130ram/*/*.lib]] {
    read_liberty $lib
}
read_verilog netlist.v
link_design $::env(TOP)
create_clock -name core -period $::env(PERIOD_NS) [get_ports clk]
set inputs [all_inputs -no_clock]
set_input_delay -max 1.0 -clock core $inputs
set_input_delay -min 0.0 -clock core $inputs
set_output_delay -max 1.0 -clock core [all_outputs]
set_output_delay -min 0.0 -clock core [all_outputs]
set_input_transition 0.1 $inputs
set_load 0.005 [all_outputs]
report_checks -path_delay max -fields {slew cap fanout input_pin} -digits 5 -group_path_count 6 > $::env(OUT)/short.rpt
report_check_types -max_slew -max_capacitance -violators -digits 5 > $::env(OUT)/violations.rpt
set c [get_clocks core]
report_checks -rise_from $c -rise_to $c -fields {slew cap fanout input_pin} -digits 5 > $::env(OUT)/rise.rpt
report_checks -fall_from $c -rise_to $c -fields {slew cap fanout input_pin} -digits 5 > $::env(OUT)/fall.rpt
set masks [get_pins -hierarchical *wmask0*]
puts "WMASK pins [llength $masks]"
if {[llength $masks]} {
    report_checks -to $masks -path_delay max -fields {slew cap fanout input_pin} -digits 5 > $::env(OUT)/masks.rpt
}
report_clock_min_period
report_clock_min_period -include_port_paths
report_worst_slack -max -digits 6
report_worst_slack -min -digits 6
