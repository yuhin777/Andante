set dir [file dirname [info script]]
foreach script [glob -directory $dir *.tcl] {
    set f [open $script]
    set complete [info complete [read $f]]
    close $f
    if {!$complete} {error "Incomplete Tcl script $script"}
}
source [file join $dir platform.tcl]
set rp ulp
proc get_clocks {args} {
    if {[lindex $args end] eq "bufg_div_BUFGCE_O"} {return freerun}
    return ulp/clk_wiz/inst/clk_in1
}
proc get_cells {args} {return ulp/clk_wiz/inst/mmcm}
proc get_pins {args} {return [lindex $args end]}
proc get_property {key obj} {
    switch -- $key {
        PERIOD {return [dict get [dict create freerun 9.999 ulp/clk_wiz/inst/clk_in1 10 CU $::period] $obj]}
        SOURCE_PINS {return ulp/clk_wiz/inst/mmcm/CLKOUT0}
        REF_PIN_NAME {return CLKOUT0}
        REF_NAME {return MMCME4_ADV}
        CLKFBOUT_MULT_F {return 8}
        DIVCLK_DIVIDE {return 1}
        CLKOUT0_DIVIDE_F {return $::divider}
        default {error "Unknown property $key"}
    }
}
foreach {period divisor} {25 20 40 32} {
    set divider $divisor
    check_ucs_reference CU
    incr divider
    if {![catch {check_ucs_reference CU}]} {error "Accepted wrong MMCM divider"}
    set divider $divisor
    set period 20
    if {![catch {check_ucs_reference CU}]} {error "Accepted a platform clock"}
}
puts "PASS offline MMCM checks"
proc set_param {args} {}
proc pr_verify {args} {
    set f [open comparison.rpt w]
    puts $f $::verdict
    close $f
}
set argc 2
set argv [list base.dcp design.dcp]
foreach verdict {{} {ERROR: incompatible} {INFO: [Vivado 12-3253] PR_VERIFY: check points base.dcp different.dcp are compatible}} {
    if {![catch {source [file join $dir compare.tcl]}] || [file exists comparison.complete]} {
        error "Accepted a missing or unrelated DFX verdict"
    }
}
set verdict {INFO: [Vivado 12-3253] PR_VERIFY: check points base.dcp and design.dcp are compatible}
source [file join $dir compare.tcl]
if {![file exists comparison.complete]} {error "Missing comparison marker"}
puts "PASS offline shell verdict checks"
