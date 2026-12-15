# A gate-level trace must be bound to this exact mapped graph.
source read.tcl
read_saif -scope $::env(SAIF_SCOPE) $::env(SAIF)
report_activity_annotation > reports/coverage.rpt
report_activity_annotation -report_annotated > reports/annotated.rpt
report_power -digits 9 > reports/power.rpt
report_power -instances [get_cells -hierarchical *] -digits 9 > reports/instances.rpt
