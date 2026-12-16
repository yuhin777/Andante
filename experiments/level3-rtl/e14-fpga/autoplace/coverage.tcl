# Inspect the current routed design and bind the paths to its saved DCP.
namespace eval ::linked_clock {}
proc ::linked_clock::core_index {name} {
    # Vivado can flatten generated scopes, escape brackets or append a replica suffix.
    regsub -all {[^[:alnum:]]+} [string tolower $name] / normalized
    foreach expr {{(?:^|/)gen/core/([01])/core(?:/|$)} {(?:^|/)gen/core([01])/core(?:/|$)} {(?:^|/)cluster/(?:u/)?core/?([01])(?:/|$)}} {
        if {[regexp $expr $normalized -> idx]} {return $idx}
    }
    return -1
}
proc ::linked_clock::finite {v} {
    return [expr {[string is double -strict $v] && ![regexp -nocase {nan|inf} $v]}]
}
proc ::linked_clock::names {objects} {
    if {![llength $objects]} {return {}}
    return [lsort -unique [get_property NAME $objects]]
}
proc ::linked_clock::sample {values limit} {
    set count [llength $values]
    if {$count <= $limit} {return $values}
    set result {}
    for {set i 0} {$i < $limit} {incr i} {
        lappend result [lindex $values [expr {wide($i)*($count-1)/($limit-1)}]]
    }
    return $result
}
proc ::linked_clock::path_fact {clk dst dt prefix} {
    variable facts
    set path [get_timing_paths -from $clk -to $dst -delay_type $dt -sort_by slack -max_paths 1 -no_report_unconstrained]
    if {[llength $path] != 1} {return 0}
    set name [get_property NAME $clk]
    if {[get_property STARTPOINT_CLOCK $path] ne $name || [get_property ENDPOINT_CLOCK $path] ne $name} {return 0}
    set slack [get_property SLACK $path]
    if {![finite $slack]} {return 0}
    dict set facts $prefix $slack
    dict set facts ${prefix}_STARTPOINT [get_property STARTPOINT_PIN $path]
    dict set facts ${prefix}_ENDPOINT [get_property ENDPOINT_PIN $path]
    return 1
}
proc ::linked_clock::measure {dcp} {
    variable facts
    set part [get_property PART [current_design]]
    dict set facts PART $part
    if {![string match -nocase {xcu250-figd2104-2L-e*} $part]} {error "Unexpected part $part"}
    set rp level0_i/level1/level1_i/ulp
    set cu $rp/openbpu4_xrt_1
    set shell_pin [get_pins -quiet $rp/plp_s_aclk_ctrl_00]
    if {[llength $shell_pin] != 1} {error "Missing fixed shell clock boundary"}
    set shell [get_clocks -of_objects $shell_pin]
    dict set facts SHELL_CLOCKS [names $shell]
    if {[llength $shell] != 1} {error "Ambiguous shell clock $shell"}
    set name [get_property NAME $shell]
    set period [get_property PERIOD $shell]
    dict set facts SHELL_PERIOD $period
    if {![finite $period] || abs($period - 20.0) >= 0.001} {error "Actual shell period $period ns"}
    set source [get_pins -quiet $cu/ap_clk]
    if {[llength $source]!=1} {error "Missing CU clock input"}
    set kernel [get_clocks -of_objects $source]
    if {[llength $kernel]!=1 || $kernel eq $shell} {error "Ambiguous generated CU clock"}
    set name [get_property NAME $kernel]
    set period [get_property PERIOD $kernel]
    dict set facts KERNEL_SOURCE_PINS [get_property SOURCE_PINS $kernel]
    if {![finite $period] || [llength [check_ucs_reference $kernel]]!=5} {error "Actual CU period $period ns"}
    set ports {}
    foreach suffix {ap_clk inst/ap_clk inst/kernel/clk} {
        set pin [get_pins -quiet $cu/$suffix]
        if {![llength $pin]} {continue}
        set clock_names [names [get_clocks -of_objects $pin]]
        lappend ports [list $pin $clock_names]
        if {[llength $clock_names] && $clock_names ne [list $name]} {error "CU pin $pin clocks $clock_names differ from $name"}
    }
    dict set facts CU_CLOCK_PINS $ports
    dict set facts KERNEL_CLOCK $name
    dict set facts KERNEL_PERIOD $period
    set fd [get_cells -hierarchical -include_replicated_objects -filter "IS_PRIMITIVE && REF_NAME =~ FD* && NAME =~ $cu*" *]
    set bycore(0) {}
    set bycore(1) {}
    foreach cell $fd {
        set idx [core_index $cell]
        if {$idx >= 0} {lappend bycore($idx) $cell}
    }
    # Recover owner labels on flattened/replicated cells if Vivado preserves
    # an original full path. Only add previously unclassified FD objects.
    set orig [get_cells -quiet -hierarchical -include_replicated_objects -filter "IS_PRIMITIVE && REF_NAME =~ FD* && ORIG_CELL_NAME =~ *gen_core* && NAME =~ $cu*" *]
    foreach cell $orig {
        if {[core_index $cell] >= 0} {continue}
        set idx [core_index [get_property ORIG_CELL_NAME $cell]]
        if {$idx >= 0} {lappend bycore($idx) $cell}
    }
    set confirmed {}
    set paths 0
    set actual [dict create]
    foreach idx {0 1} {
        set cells $bycore($idx)
        dict set facts CORE${idx}_FD_COUNT [llength $cells]
        if {![llength $cells]} {continue}
        set cpin [get_pins -of_objects $cells -filter {REF_PIN_NAME == C}]
        set dpin [get_pins -of_objects $cells -filter {REF_PIN_NAME == D}]
        set all_clocks [get_clocks -of_objects $cpin]
        set observed [names $all_clocks]
        foreach c $all_clocks {dict set actual [get_property NAME $c] [get_property PERIOD $c]}
        dict set facts CORE${idx}_CLOCKS $observed
        if {$observed ne [list $name] || [llength $cpin] != [llength $cells] || ![llength $dpin]} {continue}
        # Check individual clocks across the hierarchy. A union of clocks alone
        # could hide an unconstrained sampled pin.
        set sampled [sample $cpin 128]
        dict set facts CORE${idx}_SAMPLE_PINS [sample $sampled 8]
        set missing 0
        foreach pin $sampled {
            if {[names [get_clocks -of_objects $pin]] ne [list $name]} {incr missing}
        }
        dict set facts CORE${idx}_C_SAMPLED [llength $sampled]
        dict set facts CORE${idx}_C_UNVERIFIED $missing
        if {$missing} {continue}
        set hits 0
        foreach {dt mode} {max SETUP min HOLD} {
            incr hits [path_fact $kernel $dpin $dt CORE${idx}_$mode]
        }
        if {$hits == 2} {
            lappend confirmed $idx
            dict set facts CORE${idx}_PROVEN 1
            incr paths $hits
        }
    }
    dict set facts CU_ACTUAL_CLOCK_PERIODS $actual
    dict set facts CU_TIMED_CORES $confirmed
    dict set facts CU_SAMPLED_PATHS $paths
    if {$confirmed ne {0 1}} {error "Expected two cores on the MMCM clock, got $confirmed"}
    foreach {dt mode} {max SETUP min HOLD} {
        if {![path_fact $kernel $kernel $dt KERNEL_$mode]} {error "Missing CU-domain $mode path"}
    }
    dict set facts KERNEL_PROVEN 1
}
proc ::linked_clock::main {dcp output} {
    variable facts
    set dcp [file normalize $dcp]
    set output [file normalize $output]
    if {$dcp eq $output || ![file isfile $dcp]} {error "Invalid input/output paths"}
    set facts [dict create DCP_PATH $dcp DCP_BYTES [file size $dcp] DCP_MTIME [file mtime $dcp] \
        KERNEL_PROVEN 0 KERNEL_PERIOD NA KERNEL_CLOCK NA KERNEL_SETUP NA KERNEL_HOLD NA \
        CORE0_PROVEN 0 CORE1_PROVEN 0 CU_TIMED_CORES {} CU_SAMPLED_PATHS 0]
    set rc [catch {
        dict set facts DCP_SHA256 [lindex [exec sha256sum -- $dcp] 0]
        measure $dcp
        if {[file mtime $dcp] != [dict get $facts DCP_MTIME] || [file size $dcp] != [dict get $facts DCP_BYTES]} {error "Input changed during readback"}
    } reason]
    if {$rc} {
        dict set facts KERNEL_PROVEN 0
        dict set facts REASON $reason
        puts stderr "CLOCK PROOF INCOMPLETE: $reason"
    }
    file mkdir [file dirname $output]
    set f [open "$output.[pid].tmp" w]
    dict for {key value} $facts {puts $f "$key\t[string map [list \n { } \t { }] $value]"}
    close $f
    file rename -force "$output.[pid].tmp" $output
    return $rc
}
