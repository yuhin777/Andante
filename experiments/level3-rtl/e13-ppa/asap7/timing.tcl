# ASAP7 RVT typical NLDM. All time values use ps and capacitance uses fF.
set root /OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM
foreach kind {AO INVBUF OA SIMPLE SEQ} {
    set file [glob $root/asap7sc7p5t_${kind}_RVT_TT_nldm_2*.lib*]
    read_liberty $file
}
read_liberty reports/interface.lib
report_units
read_verilog netlist.v
link_design $::env(TOP)
set period $::env(PERIOD_PS)
create_clock -name core -period $period [get_ports clk]
set inputs [all_inputs -no_clock]
set_input_delay -max 100 -clock core $inputs
set_input_delay -min 0 -clock core $inputs
set_output_delay -max 100 -clock core [all_outputs]
set_output_delay -min 0 -clock core [all_outputs]
set_input_transition 20 $inputs
set_load 3.898 [all_outputs]
set_clock_uncertainty -setup 50 [get_clocks core]
check_setup -verbose > reports/setup.rpt
report_checks -path_delay max -fields {slew cap fanout input_pin} -digits 4 -group_path_count 10 > reports/max.rpt
report_checks -path_delay min -digits 4 -group_path_count 5 > reports/min.rpt
report_check_types -max_slew -max_capacitance -max_fanout -digits 4 > reports/design_rules.rpt
report_clock_min_period
report_clock_min_period -include_port_paths
report_worst_slack -max -digits 6
report_worst_slack -min -digits 6
source reports/banks.tcl
foreach role [lsort [array names banks]] {
    set sources {}
    set sinks {}
    foreach bank $banks($role) {
        set pin [get_pins $bank/clk]
        if {[llength $pin] != 1} {error "Bad bank clock $bank"}
        lappend sources {*}$pin
        lappend sinks {*}[get_pins $bank/*]
    }
    report_checks -from $sources -path_delay max -digits 4 > reports/from_$role.rpt
    report_checks -to $sinks -path_delay max -digits 4 > reports/to_$role.rpt
}
foreach file [lsort [glob -nocomplain *.saif]] {
    set case reports/[file rootname $file]
    puts "Reading $file"
    read_saif -scope dut $file
    report_activity_annotation > $case.coverage
    report_power -digits 9 > $case.power
    puts "Completed $file"
}
