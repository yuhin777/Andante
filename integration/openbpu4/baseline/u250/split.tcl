# Optional soft hints for XDMA 4_1. Preserve the Vitis DFX footprint,
# partitioning, clock placement and all static and shell logic.
proc ob4::split {out} {
    set rp [one [get_cells -quiet level0_i/level1/level1_i/ulp] ULP]
    set pb [one [get_pblocks -quiet pblock_dynamic_region] "dynamic Pblock"]
    if {![get_property HD.RECONFIGURABLE $rp] || [get_property IS_SOFT $pb]} {
        error "Unexpected dynamic region"
    }
    # A checkpoint can omit a reverse lookup on a hierarchical partition.
    # Verify direct membership in the named platform region instead.
    set members [get_cells -quiet -of_objects $pb]
    if {[lsearch -exact $members $rp] < 0 && $pb ni [get_pblocks -quiet -of_objects $rp]} {
        error "Cannot verify ULP membership in $pb"
    }
    set targets {}
    foreach i {0 1} slr {SLR0 SLR2} {
        set child [one [get_pblocks -quiet pblock_dynamic_$slr] "$slr Pblock"]
        if {[get_property PARENT $child] ne $pb} {error "Wrong parent for $child"}
        puts "$child soft=[get_property IS_SOFT $child]"
        foreach pattern {SLICE* RAMB18* RAMB36* URAM* DSP48*} {
            set sites [get_sites -quiet -of_objects $child -filter "NAME =~ $pattern"]
            if {![llength $sites] || [lsort -unique [get_property NAME [get_slrs -of_objects $sites]]] ne $slr} {
                error "Missing or unexpected $pattern sites in $child"
            }
            puts "$child $pattern sites=[llength $sites]"
        }
        report_utilization -pblocks $child -file $out/pre.$slr.rpt
        set cell [one [get_cells -hier -regexp [format {.*gen_core\[%d\]\.core$} $i]] "core $i"]
        if {[string first "$rp/openbpu4_xrt_1/" $cell] != 0} {error "Wrong hierarchy for $cell"}
        report_utilization -cells $cell -file $out/pre.core$i.rpt
        dict set targets $cell $slr
    }
    set l2 [one [get_cells -hier -regexp {.*/u_l2_cache$}] L2]
    report_utilization -cells $l2 -file $out/pre.l2.rpt
    dict set targets $l2 SLR0
    dict for {cell slr} $targets {
        set_property USER_SLR_ASSIGNMENT $slr $cell
        if {[get_property USER_SLR_ASSIGNMENT $cell] ne $slr} {error "Hint readback failed"}
        puts "USER_SLR_ASSIGNMENT $cell $slr"
    }
}
