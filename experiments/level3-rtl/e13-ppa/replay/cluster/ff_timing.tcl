# Use the same electrical context as tile.tcl. Activity is irrelevant to slew and load.
foreach g {AO INVBUF OA SIMPLE SEQ} {read_liberty ../work/$g.lib}
read_verilog rx.v
link_design receiver
create_clock -name core -period 3333 [get_ports clk]
set_clock_transition 20 [get_clocks core]
set_input_transition 20 [all_inputs -no_clock]
source loads.tcl
set scene [sta::cmd_scene]
set targets [open charge.tsv r]
set out [open timing.tsv w]
while {[gets $targets line] >= 0} {
    set id [lindex $line 0]
    set pin [get_pins g$id/D]
    set net [get_nets n$id]
    set rise [get_property $pin slew_max_rise]
    set fall [get_property $pin slew_max_fall]
    set load [sta::capacitance_sta_ui [$net capacitance $scene max]]
    puts $out "$id\t$rise\t$fall\t$load"
}
close $targets
close $out
