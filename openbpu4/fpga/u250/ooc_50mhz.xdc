# Standalone openbpu4_xrt OOC synthesis only. Vitis supplies the linked clock.
create_clock -period 20.000 -name ap_clk [get_ports ap_clk]

# Assume zero external delay at the kernel boundary for OOC timing estimates.
# These values do not model board or platform delays.
set_input_delay -clock [get_clocks ap_clk] 0.000 [filter [all_inputs] {NAME != ap_clk}]
set_output_delay -clock [get_clocks ap_clk] 0.000 [all_outputs]
