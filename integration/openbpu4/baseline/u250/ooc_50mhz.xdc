# Standalone openbpu4_xrt only. The linked shell supplies its own clocks.
create_clock -period 20.000 -name ap_clk [get_ports ap_clk]
# XDMA 4_1 202210_1 kernel clock buffer. Recheck this site on shell changes.
set_property HD.CLK_SRC BUFGCE_X0Y116 [get_ports ap_clk]
# Zero external delay is an OOC assumption at the kernel boundary.
set_input_delay -clock [get_clocks ap_clk] 0.000 [filter [all_inputs] {NAME != ap_clk}]
set_output_delay -clock [get_clocks ap_clk] 0.000 [all_outputs]
