set clock_pin [get_ports clk]
if {[llength $clock_pin] != 1} {error "Missing or ambiguous clock"}
create_clock -name core -period $::env(PERIOD_PS) $clock_pin
# The non-clock input transition below does not constrain the ideal clock.
set_clock_transition 20 [get_clocks core]
set incoming [all_inputs -no_clock]
set outgoing [all_outputs]
if {[llength $incoming] + 1 != [llength [all_inputs]]} {error "Clock exclusion failed"}
puts "IO_BITS [llength $incoming] [llength $outgoing]"
set_input_delay -max 100 -clock core $incoming
set_input_delay -min 0 -clock core $incoming
set_input_transition 20 $incoming
set_output_delay -max 100 -clock core $outgoing
set_output_delay -min 0 -clock core $outgoing
set_load 3.898 $outgoing
set_clock_uncertainty -setup 50 [get_clocks core]
