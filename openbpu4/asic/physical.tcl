# Logic-only module feasibility. No placeholder SRAM footprints.
set platform $::env(PLATFORM)
read_lef $platform/lef/asap7_tech_1x_201209.lef
read_lef $platform/lef/asap7sc7p5t_28_R_1x_220121a.lef
source read.tcl
initialize_floorplan -utilization 35 -aspect_ratio 1.0 -core_space 2 -site asap7sc7p5t
source $platform/openRoad/make_tracks.tcl
source $platform/setRC.tcl
set_routing_layers -signal M2-M7 -clock M4-M7
place_pins -hor_layers {M4 M6} -ver_layers {M5 M7}
global_placement -density 0.65
detailed_placement
check_placement
estimate_parasitics -placement
clock_tree_synthesis -buf_list {BUFx4_ASAP7_75t_R BUFx8_ASAP7_75t_R} \
    -root_buf BUFx8_ASAP7_75t_R -sink_clustering_enable -sink_clustering_size 16
detailed_placement
set_propagated_clock [all_clocks]
estimate_parasitics -placement
repair_timing -hold -hold_margin 12 -max_buffer_percent 20
detailed_placement
check_placement
global_route -congestion_iterations 50 -verbose
estimate_parasitics -global_routing -spef_file reports/gr.spef
report_design_area
report_clock_skew
report_worst_slack -max
report_worst_slack -min
foreach path {max min} {
    report_checks -path_delay $path -format full_clock_expanded \
        -fields {cap slew fanout} -digits 4 > reports/gr_$path.rpt
}
report_check_types -max_slew -max_capacitance -violators > reports/gr_electrical.rpt
write_verilog reports/gr.v
write_def reports/gr.def
