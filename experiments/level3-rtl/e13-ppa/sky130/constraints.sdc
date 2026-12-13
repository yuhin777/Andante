create_clock -name core -period 100 [get_ports clk]
set inputs [all_inputs -no_clock]
set_input_delay -max 1.0 -clock core $inputs
set_input_delay -min 0.0 -clock core $inputs
set_output_delay -max 1.0 -clock core [all_outputs]
set_output_delay -min 0.0 -clock core [all_outputs]
set_input_transition 0.1 $inputs
set_load 0.005 [all_outputs]
