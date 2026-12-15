foreach group {AO INVBUF OA SIMPLE SEQ} {read_liberty work/$group.lib}
report_units
read_verilog work/netlist.v
link_design reuse
create_clock -name core -period @PERIOD@ [get_ports clk]
set_clock_transition 20 [get_clocks core]
set_clock_uncertainty -setup 50 [get_clocks core]
report_clock_properties
set r [get_ports response_i*]
set parts [get_ports {partial_o* active_o*}]
set fp [get_ports {lhs_o* rhs_o*}]
set en [get_ports {read_o enable_o*}]
puts "PORTS [llength $r] [llength $parts] [llength $fp] [llength $en]"
set_input_transition 20 [all_inputs -no_clock]
set_input_delay -min 0 -clock core [all_inputs -no_clock]
set_input_delay -max 100 -clock core [all_inputs -no_clock]
set_input_delay -max @CQ@ -clock core $r
set_output_delay -min 0 -clock core [all_outputs]
set_output_delay -max 100 -clock core [all_outputs]
set_load 3.898 [all_outputs]
check_setup -verbose > @OUT@/setup.rpt
foreach side {min max} {
    report_worst_slack -$side -digits 6
    report_tns -$side -digits 6
    set fmt {-digits 4 -fields {slew cap fanout input_pin}}
    report_checks -path_delay $side {*}$fmt -group_path_count 8 > @OUT@/global_${side}.rpt
    report_checks -path_delay $side -from $r {*}$fmt > @OUT@/response_${side}.rpt
    report_checks -path_delay $side -from [all_registers -clock_pins] -to [all_registers -data_pins] {*}$fmt > @OUT@/reg_${side}.rpt
    report_checks -path_delay $side -to $parts {*}$fmt > @OUT@/partials_${side}.rpt
    report_checks -path_delay $side -to $en {*}$fmt > @OUT@/union_${side}.rpt
    report_checks -path_delay $side -to $fp {*}$fmt > @OUT@/context_${side}.rpt
}
report_check_types -max_slew -max_capacitance -max_fanout -violators -digits 5 > @OUT@/electrical.rpt
puts "REUSE_DONE"
