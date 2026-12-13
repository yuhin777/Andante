# One mapped design. Every sample covers the same set of names.
set platform /OpenROAD-flow-scripts/flow/platforms
read_liberty $platform/sky130hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib
foreach lib [lsort [glob $platform/sky130ram/*/*.lib]] {
    read_liberty $lib
}
read_verilog netlist.v
link_design $::env(TOP)
set period [expr {double($::env(PERIOD_PS)) / 1000.0}]
create_clock -name core -period $period [get_ports clk]
set inputs [all_inputs -no_clock]
set_input_delay -max 1.0 -clock core $inputs
set_input_delay -min 0.0 -clock core $inputs
set_output_delay -max 1.0 -clock core [all_outputs]
set_output_delay -min 0.0 -clock core [all_outputs]
set_input_transition 0.1 $inputs
set_load 0.005 [all_outputs]
report_checks -path_delay max -fields {slew cap fanout input_pin} -digits 4 -group_path_count 10 > power/max.rpt
report_checks -path_delay min -digits 4 -group_path_count 5 > power/min.rpt
report_check_types -max_slew -max_capacitance -max_fanout -digits 4 > power/design_rules.rpt
report_clock_min_period
report_clock_min_period -include_port_paths
report_worst_slack -max -digits 6
report_worst_slack -min -digits 6
set first 1
foreach file [lsort [glob *.saif]] {
    set output power/[file rootname $file]
    puts "Activity $file"
    read_saif -scope dut $file
    report_activity_annotation > $output.coverage
    if {$first} {
        report_activity_annotation -report_annotated > power/annotated.rpt
        set first 0
    }
    report_power -digits 8 > $output.power
    puts "Completed $file"
}
