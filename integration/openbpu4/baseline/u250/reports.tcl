# Vivado reports shared by the isolated engine and linked cluster.
namespace eval ob4 {}

proc ob4::one {objects label} {
    if {[llength $objects] != 1} {error "Expected one $label, found $objects"}
    return [lindex $objects 0]
}

proc ob4::registers {instance clk} {
    if {$instance ne ""} {current_instance $instance}
    set regs [get_cells -hier -include_replicated_objects -filter {IS_PRIMITIVE && REF_NAME =~ FD*} *]
    if {$instance ne ""} {current_instance}
    if {![llength $regs]} {error "No registers in $instance"}
    set pins [get_pins -of_objects $regs -filter {REF_PIN_NAME == C}]
    if {[llength $pins] != [llength $regs] ||
        [one [get_clocks -of_objects $pins] "register domain"] ne $clk} {
        error "Missing or conflicting register clocks in $instance"
    }
    # check_timing also tests for missing clocks across the whole design.
    return $regs
}

proc ob4::report {out stage clk mode} {
    set prefix [file join $out $stage]
    write_checkpoint -force $prefix.dcp
    set clk [one $clk "kernel clock"]
    if {abs([get_property PERIOD $clk] - 20.0) > 0.001} {error "Unexpected clock period"}
    report_clocks -file $prefix.clocks.rpt
    check_timing -verbose -file $prefix.check_timing.rpt
    report_timing_summary -delay_type min_max -max_paths 5 -report_unconstrained -file $prefix.timing.rpt
    report_utilization -hierarchical -hierarchical_depth 12 -file $prefix.hierarchy.rpt
    set ram_options {}
    if {$mode eq "engine"} {lappend ram_options -include_path_info}
    report_ram_utilization -include_lutram {*}$ram_options -file $prefix.ram.rpt -csv $prefix.ram.csv
    report_high_fanout_nets -max_nets 50 -load_types -file $prefix.fanout.rpt
    set fd [open $prefix.primitives.tsv w]
    puts $fd "primitive\tinstance\tlocation"
    set cells [get_cells -hier -filter {IS_PRIMITIVE && (REF_NAME =~ RAM* || REF_NAME =~ URAM* || REF_NAME =~ DSP*)}]
    foreach ref [get_property REF_NAME $cells] name [get_property NAME $cells] loc [get_property LOC $cells] {
        puts $fd "$ref\t$name\t$loc"
    }
    close $fd
    if {$stage ne "synth"} {
        report_utilization -slr -file $prefix.slr.rpt
        if {$stage eq "placed"} {report_design_analysis -congestion -file $prefix.congestion.rpt}
    }
    set fd [open $prefix.status.tsv w]
    puts $fd "clock\t[get_property NAME $clk]"
    puts $fd "period_ns\t[get_property PERIOD $clk]"
    set instance ""
    if {$mode ne "engine" && $stage ne "synth"} {
        set instance [one [get_cells level0_i/level1/level1_i/ulp/openbpu4_xrt_1/inst] "CU"]
    } else {
        set port [expr {$mode eq "engine" ? "clk" : "ap_clk"}]
        set inputs [filter [all_inputs] "NAME != $port"]
        if {[llength $inputs]+1 != [llength [all_inputs]]} {error "Expected one clock input"}
        puts $fd "data_inputs\t[llength $inputs]"
        puts $fd "outputs\t[llength [all_outputs]]"
        puts $fd "clock_site\t[get_property HD.CLK_SRC [get_ports $port]]"
    }
    puts $fd "kernel_registers\t[llength [registers $instance $clk]]"
    foreach delay {max min} {
        foreach scope {global kernel} {
            set options {}
            if {$scope eq "kernel"} {set options [list -from $clk -to $clk]}
            set path [one [get_timing_paths {*}$options -delay_type $delay -max_paths 1 -sort_by slack] "$scope $delay path"]
            puts $fd "${scope}_$delay\t[get_property SLACK $path]"
            report_timing {*}$options -delay_type $delay -max_paths 12 -input_pins -file $prefix.$scope.$delay.rpt
        }
    }
    if {$mode ne "engine"} {
        set engines [get_cells -quiet -hier -filter {REF_NAME =~ *openbpu4_fold_engine* || ORIG_REF_NAME =~ *openbpu4_fold_engine*}]
        set expected [expr {$mode eq "folded" ? 2 : 0}]
        if {[llength $engines] != $expected} {error "Wrong engine count in $mode, found $engines"}
        set i 0
        foreach engine $engines {
            puts $fd "engine$i\t$engine"
            if {$stage ne "synth"} {
                report_utilization -slr -cells $engine -file $prefix.engine$i.rpt
            }
            incr i
        }
        foreach i {0 1} {
            set re [format {.*gen_core\[%d\]\.core$} $i]
            set cell [one [get_cells -hier -regexp $re] "core $i"]
            if {$stage ne "synth"} {report_utilization -slr -cells $cell -file $prefix.core$i.rpt}
            set regs [registers $cell $clk]
            set data [get_pins -of_objects $regs -filter {REF_PIN_NAME == D}]
            if {![llength $data]} {error "No data pins in core $i"}
            puts $fd "core${i}_registers\t[llength $regs]"
            foreach delay {max min} {
                set p [one [get_timing_paths -from $clk -to $data -delay_type $delay -max_paths 1 -no_report_unconstrained] "core $i $delay path"]
                foreach key {STARTPOINT_CLOCK ENDPOINT_CLOCK} {
                    if {[get_property $key $p] ne [get_property NAME $clk]} {error "Core clock mismatch"}
                }
                puts $fd "core${i}_$delay\t[get_property SLACK $p]"
            }
        }
        if {$stage ne "synth"} {
            set l2 [one [get_cells -hier -regexp {.*/u_l2_cache$}] L2]
            report_utilization -slr -cells $l2 -file $prefix.l2.rpt
            set pcie [one [get_clocks -quiet pcie_ip_user_clk] "PCIe clock"]
            puts $fd "pcie_period_ns\t[get_property PERIOD $pcie]"
            foreach delay {max min} {
                report_timing -from $pcie -to $pcie -delay_type $delay -max_paths 12 -input_pins -file $prefix.pcie.$delay.rpt
            }
            set rules [get_drc_checks HDPR*]
            if {![llength $rules]} {error "No HDPR checks available"}
            report_drc -checks $rules -name ob4_$stage -file $prefix.dfx.rpt
            set errors 0
            foreach v [get_drc_violations -quiet -name ob4_$stage] {
                if {[string tolower [get_property SEVERITY $v]] in {error fatal {critical warning} critical_warning}} {
                    incr errors
                }
            }
            puts $fd "dfx_errors\t$errors"
        }
    }
    if {$stage in {routed final}} {
        report_route_status -file $prefix.route.rpt
        puts $fd "fully_routed\t[report_route_status -boolean_check ROUTED_FULLY]"
        puts $fd "route_errors\t[report_route_status -boolean_check ERRORS_IN_ROUTES]"
    }
    close $fd
}

proc ob4::linked {out stage mode} {
    set ulp level0_i/level1/level1_i/ulp
    set pin [one [get_pins -quiet $ulp/plp_s_aclk_ctrl_00] "fixed clock source"]
    set shell [one [get_clocks -of_objects $pin] "shell clock"]
    set cu [one [get_pins -quiet $ulp/openbpu4_xrt_1/inst/ap_clk] "linked clock pin"]
    if {[one [get_clocks -of_objects $cu] "linked clock"] ne $shell} {error "CU clock differs from shell"}
    report $out $stage $shell $mode
}
