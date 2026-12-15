# ASAP7 RVT TT NLDM. Ideal clock and nets. Times in ps, loads in fF.
foreach group {AO INVBUF OA SIMPLE SEQ} {read_liberty work/$group.lib}
if {$::env(HAS_BANKS)} {read_liberty reports/interface.lib}
report_units
read_verilog work/netlist.v
link_design $::env(TOP)
source constraints.tcl
