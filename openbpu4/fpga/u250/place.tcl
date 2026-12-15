# The platform shell and both compute cores remain free to span SLRs.
# Constrain the L2 and its AXI master beside the DDR[0] interface.
set l2 [get_cells -quiet -hierarchical -filter {REF_NAME =~ openbpu4_l2_cache* || ORIG_REF_NAME =~ openbpu4_l2_cache*}]
if {[llength $l2] != 1} { error "Expected one OpenBPU4 L2 in the linked design" }
set_property USER_SLR_ASSIGNMENT SLR0 $l2
