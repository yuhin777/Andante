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
    lappend args -generic ENABLE_FOLD=$enabled
    if {$action eq "synth"} {
        read_xdc integration/openbpu4/baseline/u250/synth.xdc
        read_xdc integration/openbpu4/baseline/u250/ooc_50mhz.xdc
    }
} elseif {$top ne "openbpu4_fold_engine"} {
    error "Unknown synthesis target $top"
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
puts "PASS Vivado $action $top ENABLE_FOLD=$enabled"
