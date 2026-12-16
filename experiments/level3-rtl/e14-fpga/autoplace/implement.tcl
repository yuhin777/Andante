# Keep the placed and optimized design in the same Vivado process for routing.
source [file join [file dirname [info script]] platform.tcl]
source [file join [file dirname [info script]] coverage.tcl]
lassign $argv dcp platform arm mhz recipe
if {$argc != 5 || $arm ni {native andante} || $mhz ni {25 40} ||
    $recipe ni {spread balance}} {error "Unexpected implementation arguments"}
set divisor [expr {800 / $mhz}]

proc boundary {name} {
    set rule [one [get_drc_checks HDPR-5] rule]
    if {![get_property IS_ENABLED $rule] || [get_property SEVERITY $rule] ne "Error" ||
        ![get_property HD.RECONFIGURABLE $::rp] || [get_property IS_SOFT $::pblock] ||
        ![get_property EXCLUDE_PLACEMENT $::pblock] || ![get_property CONTAIN_ROUTING $::pblock]} {
        error "RP or platform rule changed"
    }
    check_ucs_reference [one [get_clocks -of_objects $::kernelPin] CU]
    set pins [get_pins -of_objects $::rp]
    set locked [lsort [get_pplocs -pins $pins -locked]]
    set f [open $name.nodes w]
    puts $f [join $locked "\n"]
    close $f
    set free [get_pplocs -pins $pins -count -unlocked]
    set table [dict create]
    set active 0
    set f [open $name.pins w]
    foreach pin $pins {
        set loc [get_property -quiet HD.PARTPIN_LOCS $pin]
        set range [get_property -quiet HD.PARTPIN_RANGE $pin]
        if {$pin eq "" || [dict exists $table $pin] || $loc ne ""} {error "Unexpected PartPin $pin"}
        dict set table $pin $range
        if {$range ne ""} {incr active}
        puts $f "$pin\t$loc\t$range"
    }
    close $f
    if {[dict size $table] != 8963 || [llength [lsort -unique $locked]] != 260 || [llength $locked] != 260} {error "Wrong platform inventory"}
    if {$name ne "routed" && $active != 8498} {error "Missing pre-route ranges"}
    if {($active && !$free) || (!$active && $free)} {error "Automatic location mismatch"}
    if {$name eq "placed"} {
        set ::reference $table
        set ::locked_nodes $locked
        return
    }
    # The router can consume all automatic ranges. Reject partial loss,
    # changed names or changed locked nodes. Run pr_verify separately.
    if {$locked ne $::locked_nodes || $active ni {0 8498}} {error "Partition mismatch"}
    dict for {pin range} $table {
        if {![dict exists $::reference $pin] ||
            ($active && $range ne [dict get $::reference $pin])} {error "Changed PartPin $pin"}
    }
}

proc reports {name} {
    report_utilization -slr -file $name-slr.rpt
    dict for {key cell} [dict create core0 [dict get $::cores 0] core1 [dict get $::cores 1] L2 $::l2] {
        report_utilization -slr -cells $cell -file $name-$key.rpt
    }
    report_design_analysis -congestion -file $name-congestion.rpt
    report_timing_summary -delay_type min_max -report_unconstrained -file $name-timing.rpt
    report_clocks -file $name-clocks.rpt
    check_timing -file $name-check.rpt
    set f [open $name-check.rpt r]
    set text [read $f]
    close $f
    foreach key {no_clock unconstrained_internal_endpoints multiple_clock generated_clocks loops latch_loops} {
        if {![regexp [format {checking %s \(0\)} $key] $text]} {error "Check $name $key"}
    }
    foreach dt {max min} {
        report_timing -from $::clk -to $::clk -delay_type $dt -input_pins \
            -max_paths 12 -nworst 1 -file $name-kernel-$dt.rpt
    }
}

load_checkpoint $dcp $arm
set_param general.maxThreads [expr {$recipe eq "spread" && $mhz == 40 ? 8 : 4}]
restore_children
guide_pipeline
automatic_partition
if {$recipe eq "spread"} {
    place_design -directive AltSpreadLogic_high
} else {
    place_design -directive SSI_BalanceSLRs
}
write_checkpoint placed.dcp
reports placed
boundary placed
phys_opt_design -directive RuntimeOptimized
write_checkpoint optimized.dcp
report_timing_summary -delay_type min_max -report_unconstrained -file optimized-timing.rpt
boundary optimized
set directive [expr {$recipe eq "spread" ? "AlternateCLBRouting" : "MoreGlobalIterations"}]
set failed [catch {route_design -directive $directive} why]
write_checkpoint routed.dcp
report_route_status -ignore_cache -file routed-status.rpt
reports routed
report_drc -file routed-drc.rpt
if {$failed} {error $why}
if {![report_route_status -boolean_check ROUTED_FULLY] ||
    [report_route_status -boolean_check ERRORS_IN_ROUTES]} {error "Incomplete route"}
boundary routed
report_drc -checks HDPR-5 -file routed-hdpr.rpt
if {[llength [get_drc_violations -quiet]]} {error "HDPR-5 violations"}
report_clock_interaction -delay_type min_max -file routed-interaction.rpt
report_cdc -details -show_waiver -file routed-cdc.rpt
report_bus_skew -file routed-skew.rpt
if {[::linked_clock::main routed.dcp clocks.tsv]} {error "Incomplete clock coverage"}
if {$arm eq "andante"} {
    set query [get_cells -quiet -hier -filter {NAME =~ *g_slice* && REF_NAME =~ RAMB* && NAME =~ *scorer*}]
    if {[llength $query] != 16} {error "Unexpected scorer memory count"}
    foreach dt {max min} {
        report_timing -delay_type $dt -from $query -to $clk -max_paths 8 -input_pins -file query-out-$dt.rpt
        report_timing -delay_type $dt -to $query -from $clk -max_paths 8 -input_pins -file query-in-$dt.rpt
    }
}
report_drc -ruledecks bitstream_checks -file bitchecks.rpt
close_design
close [open reports.complete w]
