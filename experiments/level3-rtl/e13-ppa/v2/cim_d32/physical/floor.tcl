# Equal die, signal pins, process and cycle target. Propagate the synthesized tree.
set platform /OpenROAD-flow-scripts/flow/platforms/asap7
read_lef $platform/lef/asap7_tech_1x_201209.lef
read_lef $platform/lef/asap7sc7p5t_28_R_1x_220121a.lef
foreach group {AO INVBUF OA SIMPLE SEQ} {read_liberty work/$group.lib}
set arch $::env(ARCH)
set style $::env(STYLE)
set out raw/$arch-$style
read_verilog $arch.v
link_design d32
create_clock -name core -period 3333 [get_ports clk]
set_clock_transition 20 [get_clocks core]
set_clock_uncertainty -setup 50 [get_clocks core]
set_input_transition 20 [all_inputs -no_clock]
set_input_delay -min 0 -clock core [all_inputs -no_clock]
set_input_transition 160 [get_ports response_i*]
set_input_delay -max 1200 -clock core [get_ports response_i*]
set_input_delay -max 100 -clock core [get_ports {key_i* read_i load_key_i}]
set_output_delay -min 0 -clock core [all_outputs]
set_output_delay -max 100 -clock core [all_outputs]
set_load 3.898 [all_outputs]
initialize_floorplan -die_area {0 0 36 36} -core_area {0.54 0.54 35.46 35.46} -site asap7sc7p5t
source $platform/openRoad/make_tracks.tcl
source $platform/setRC.tcl
# Reserve separate sides for enables and reduced results. A single port per
# 252 nm corresponds to 32.256 um of usable Q interface.
proc pin {name layer x y} {
    place_pin -pin_name $name -layer $layer -location [list $x $y] -pin_size {0.036 0.036}
}
for {set i 0} {$i<128} {incr i} {
    set x [expr {1.8+0.252*$i}]
    if {$style eq "twin"} {
        set x [expr {$x+($i<64 ? -0.756 : 0.756)}]
    }
    if {$style eq "mirror"} {
        # Each half has one 64-bit edge across the center 16.128 um.
        set x [expr {9.9+0.252*($i<64 ? $i : (31-int($i/4))*4+$i%4)}]
        set y [expr {$i<64 ? 0.018 : 35.982}]
        pin [format {response_i[%d]} $i] M5 $x $y
        pin [format {key_i[%d]} $i] M5 [expr {$x+0.108}] $y
        continue
    }
    pin [format {response_i[%d]} $i] M5 $x 0.018
    if {$style ne "separate"} {
        pin [format {key_i[%d]} $i] M5 [expr {$x+0.108}] 0.018
    } else {
        pin [format {key_i[%d]} $i] M5 $x 35.982
    }
}
if {$arch eq "held_c12"} {
    pin steer_o M4 0.018 1.8
} else {
for {set i 0} {$i<32} {incr i} {
    pin [format {steer_o[%d]} $i] M4 0.018 [expr {1.8+1.008*$i}]
}
}
for {set i 0} {$i<26} {incr i} {
    pin [format {partial_o[%d]} $i] M4 35.982 [expr {2.0+1.2*$i}]
}
pin active_o M4 35.982 34
pin clk M4 0.018 35.1
pin read_i M4 0.018 34.7
pin load_key_i M4 0.018 34.3
global_placement -density 0.65
detailed_placement
check_placement
estimate_parasitics -placement
set_routing_layers -signal M2-M7 -clock M4-M7
clock_tree_synthesis -buf_list {BUFx4_ASAP7_75t_R BUFx8_ASAP7_75t_R} -root_buf BUFx8_ASAP7_75t_R -sink_clustering_enable -sink_clustering_size 16
detailed_placement
set_propagated_clock [all_clocks]
estimate_parasitics -placement
report_worst_slack -min
report_worst_slack -max
repair_timing -hold -hold_margin 12 -max_buffer_percent 20
detailed_placement
check_placement
global_route -congestion_iterations 50 -verbose
estimate_parasitics -global_routing -spef_file $out/gr.spef
report_design_area
report_clock_skew
report_worst_slack -max
report_worst_slack -min
foreach path {max min} {
    report_checks -path_delay $path -format full_clock_expanded -fields {cap slew fanout} -digits 4 > $out/$path.rpt
}
report_checks -from [get_ports response_i*] -format full_clock_expanded -fields {cap slew fanout} -digits 4 > $out/q.rpt
report_check_types -max_slew -max_capacitance -violators > $out/electrical.rpt
write_sdf -digits 5 $out/placed.sdf
write_verilog $out/placed.v
write_def $out/placed.def
puts "FINISHED"
exit
