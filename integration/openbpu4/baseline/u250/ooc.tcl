# Standalone runs use the exact production file list. Do not import these
# constraints into the platform link, which supplies its own propagated clocks.
set kit [file dirname [file normalize [info script]]]
source [file join $kit reports.tcl]
proc run_ooc {kit mode output} {
    set engine [expr {$mode eq "engine"}]
    if {$mode ni {native engine folded}} {error "Expected native, engine or folded"}
    set fold [expr {$mode eq "folded"}]
    set top [expr {$engine ? "openbpu4_fold_engine" : "openbpu4_xrt"}]
    set port [expr {$engine ? "clk" : "ap_clk"}]
    set output [file normalize $output]
    set_param general.maxThreads 4
    read_verilog -sv [file join $output VortexFPU.sv]
    set f [open rtl/openbpu4/baseline/files.f r]
    while {[gets $f src] >= 0} {
        set src [string trim $src]
        if {$src ne ""} {read_verilog -sv $src}
    }
    close $f
    set args {}
    if {$engine} {
        read_xdc [file join $kit engine_50mhz.xdc]
    } else {
        read_xdc [file join $kit synth.xdc]
        read_xdc [file join $kit ooc_50mhz.xdc]
        set args [list -generic ENABLE_IDX=0 -generic ENABLE_FOLD=$fold]
    }
    synth_design -part xcu250-figd2104-2L-e -mode out_of_context -top $top {*}$args
    set clk [get_clocks -of_objects [get_ports $port]]
    if {[get_property HD.CLK_SRC [get_ports $port]] ne "BUFGCE_X0Y116"} {
        error "OOC clock source missing"
    }
    ob4::report $output synth $clk $mode
    if {!$engine} {return}
    write_verilog -mode funcsim [file join $output engine_funcsim.v]
    opt_design
    place_design
    ob4::report $output placed $clk $mode
    phys_opt_design
    route_design
    ob4::report $output routed $clk $mode
}
if {[catch {run_ooc $kit {*}$argv}]} {
    puts stderr $::errorInfo
    exit 1
}
exit 0
