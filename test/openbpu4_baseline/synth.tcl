# Out-of-context RTL elaboration or synthesis for the U250 device.
# Launch from the repository root via synth.sh vivado.
lassign $argv top enabled action
set out [file join $::env(OB4_BUILD) synth-${top}-${enabled}]
file mkdir $out
set part xcu250-figd2104-2L-e
set_param general.maxThreads 6
read_verilog -sv [file join $::env(OB4_BUILD) VortexFPU.sv]
set sources [open rtl/openbpu4/baseline/files.f]
while {[gets $sources path] >= 0} {
    if {[string trim $path] ne ""} { read_verilog -sv $path }
}
close $sources
set args [list -top $top -part $part -mode out_of_context -verilog_define SYNTHESIS]
if {$top eq "openbpu4_xrt"} {
    lappend args -generic ENABLE_IDX=$enabled
    if {$action eq "synth"} {
        read_xdc integration/openbpu4/baseline/u250/synth.xdc
        set timing [file join $out clock.xdc]
        set fh [open $timing w]
        puts $fh {create_clock -period 20.000 -name ap_clk [get_ports ap_clk]}
        close $fh
        read_xdc $timing
    }
} else {
    lappend args -generic DOT_P=2
}
if {$action eq "elab"} {
    synth_design -rtl {*}$args
} else {
    synth_design {*}$args
    if {$top eq "openbpu4_xrt"} {
        report_timing_summary -file [file join $out estimated_timing.rpt]
    }
    report_utilization -hierarchical -file [file join $out utilization.rpt]
    report_utilization -file [file join $out resources.rpt]
}
puts "PASS Vivado $action $top ENABLE_IDX=$enabled"
