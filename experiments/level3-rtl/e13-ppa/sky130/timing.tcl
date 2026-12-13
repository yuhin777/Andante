# One typical-corner, ideal-clock pre-layout screen. OpenRAM output
# launch edges come from the macro Liberty files.
set top $::env(TOP)
set dir $::env(OUT)
read_liberty $::env(LIB)
foreach lib [lsort [glob $::env(PLATFORM)/sky130ram/*/*.lib]] {
    read_liberty $lib
}
read_verilog build/netlist.v
link_design $top
set period $::env(PERIOD_NS)
create_clock -name core -period $period [get_ports clk]
set inputs [all_inputs -no_clock]
set_input_delay -max 1.0 -clock core $inputs
set_input_delay -min 0.0 -clock core $inputs
set_output_delay -max 1.0 -clock core [all_outputs]
set_output_delay -min 0.0 -clock core [all_outputs]
set_input_transition 0.1 $inputs
set_load 0.005 [all_outputs]
check_setup -verbose > $dir/setup.rpt
report_checks -path_delay max -fields {slew cap fanout input_pin} -digits 4 -group_path_count 10 > $dir/max.rpt
report_checks -path_delay min -digits 4 -group_path_count 5 > $dir/min.rpt
report_check_types -max_slew -max_capacitance -max_fanout -digits 4 > $dir/design_rules.rpt
report_worst_slack -max -digits 4
report_worst_slack -min -digits 4
report_clock_min_period
report_clock_min_period -include_port_paths
# The cluster uses the matched SAIF pass in activity/power.tcl.
# Default activity is useful only for small block smoke tests.
if {$top ne "openbpu4_cluster_top"} {
    report_power -digits 8 > $dir/default_power.rpt
}
