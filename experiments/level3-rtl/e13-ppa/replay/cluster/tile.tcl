foreach g {AO INVBUF OA SIMPLE SEQ} {read_liberty ../work/$g.lib}
read_verilog rx.v
link_design receiver
create_clock -name core -period 3333 [get_ports clk]
set_clock_transition 20 [get_clocks core]
set_input_transition 20 [all_inputs -no_clock]
source loads.tcl
read_saif -scope dut pins.saif
report_activity_annotation -report_annotated > annotated.rpt
report_power -instances [get_cells g*] -digits 9 > cells.rpt
