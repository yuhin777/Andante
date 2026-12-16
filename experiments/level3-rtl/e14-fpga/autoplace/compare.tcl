# Check the actual DFX verdict even when the Vivado Tcl command returns no value.
if {$argc != 2} {error "Expected locked and routed checkpoints"}
set_param general.maxThreads 4
lassign $argv shell routed
pr_verify -full_check -file comparison.rpt $shell $routed
set f [open comparison.rpt r]
set report [string trim [read $f]]
close $f
set verdict "INFO: \[Vivado 12-3253\] PR_VERIFY: check points $shell and $routed are compatible"
if {[lindex [split $report "\n"] end] ne $verdict ||
    [regexp -line {^(ERROR|CRITICAL WARNING):} $report]} {
    error "No positive compatibility verdict for this pair"
}
close [open comparison.complete w]
