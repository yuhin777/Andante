source read.tcl
report_clock_properties
check_setup -verbose > reports/check_setup.rpt
foreach mode {max min} {
    set detail [list -path_delay $mode -fields {slew cap fanout input_pin} -digits 4]
    report_checks {*}$detail -group_path_count 100 > reports/$mode.rpt
    report_checks -from [all_registers -clock_pins] -to [all_registers -data_pins] \
        {*}$detail > reports/reg_$mode.rpt
    report_worst_slack -$mode -digits 6
    report_wns -$mode -digits 6
    report_tns -$mode -digits 6
    report_checks -from $incoming {*}$detail > reports/in_$mode.rpt
    report_checks -to $outgoing {*}$detail > reports/ports_$mode.rpt
    if {$::env(TOP) eq "openbpu4_cluster_top"} {
        # Query the current receiver graph. Flop names change across mappings.
        set ddr [get_ports ddr_bytes_i*]
        if {[llength $ddr] != 64} {error "Incomplete DDR size input bus"}
        foreach edge {rise fall} {
            report_checks -from $ddr -${edge}_to [all_registers -data_pins] {*}$detail \
                -group_path_count 256 -endpoint_path_count 1 > reports/ddr_${edge}_$mode.rpt
        }
    }
}
if {$::env(HAS_BANKS)} {
    source reports/banks.tcl
    foreach role [lsort [array names banks]] {
        set starts {}
        set ends {}
        foreach name $banks($role) {
            set pin [get_pins $name/clk]
            if {[llength $pin] != 1} {error "Bad clock pin $name"}
            lappend starts {*}$pin
            lappend ends {*}[get_pins $name/*]
        }
        puts "MACRO $role [llength $starts] [llength $ends]"
        if {$role eq "iram"} {set iram_start $starts}
        if {$role eq "smem"} {set smem_end $ends}
        foreach mode {min max} {
            set detail [list -path_delay $mode -fields {slew cap fanout input_pin} -digits 4]
            report_checks -from $starts {*}$detail > reports/from_${role}_$mode.rpt
            report_checks -to $ends {*}$detail > reports/to_${role}_$mode.rpt
        }
    }
    if {$::env(TOP) eq "openbpu4_cluster_top"} {
        foreach mode {min max} {
            report_checks -from $iram_start -to $smem_end -path_delay $mode -digits 4 \
                -fields {slew cap fanout input_pin} > reports/iram_smem_$mode.rpt
        }
    }
}
report_clock_min_period
report_clock_min_period -include_port_paths
report_check_types -max_slew -max_capacitance -max_fanout -violators -digits 4 > reports/violations.rpt
report_check_types -min_pulse_width -min_period -recovery -removal -violators -digits 6 > reports/pulse.txt
report_check_types -max_delay -min_delay -violators -max_count 2000 -format end -digits 6 > reports/failing.txt
# Report a separate uniform stress limit only after completing the library checks.
set_max_transition 320 [current_design]
set_max_fanout 8 [current_design]
report_check_types -max_slew -max_fanout -violators -digits 4 > reports/stress.rpt
