# Standalone folded engine on the same U250 clock source as the XRT OOC run.
create_clock -period 20.000 -name clk [get_ports clk]
set_property HD.CLK_SRC BUFGCE_X0Y116 [get_ports clk]
set_input_delay -clock [get_clocks clk] 0.000 [filter [all_inputs] {NAME != clk}]
set_output_delay -clock [get_clocks clk] 0.000 [all_outputs]
