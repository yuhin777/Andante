proc one {items what} {
    if {[llength $items] != 1} {error "Expected exactly one $what. Got [llength $items]"}
    return [lindex $items 0]
}
# The platform uses a generated free-running clock. Check its source and
# propagated period rather than replacing the generated constraint.
proc check_ucs_reference {clk} {
    set ref [one [get_clocks -quiet bufg_div_BUFGCE_O] freerun]
    set t0 [get_property PERIOD $ref]
    set u [get_property PERIOD $clk]
    set src [one [get_property SOURCE_PINS $clk] output]
    set pin [one [get_pins -quiet $src] mmcm_out]
    set mmcm [one [get_cells -quiet -of_objects $pin] mmcm]
    if {[get_property REF_PIN_NAME $pin] ne "CLKOUT0" ||
        ![string match MMCME4* [get_property REF_NAME $mmcm]] ||
        ![string match "$::rp/clk_wiz/*" $mmcm]} {error "Unexpected CU clock source $src"}
    set master [one [get_clocks -quiet -of_objects [get_pins $mmcm/CLKIN1]] source_clock]
    # The native Vitis Clocking Wizard creates its own 10 ns primary clock
    # on clk_in1. Keep this constraint and also report the upstream shell.
    set t [get_property PERIOD $master]
    if {$master ne "$::rp/clk_wiz/inst/clk_in1" || abs($t-10.0)>0.0001 ||
        abs($t0-9.999)>0.0001 || abs($u-$t*$::divisor/8.0)>0.0001} {
        error "Inconsistent derived clock $src $master $t $u"
    }
    foreach {param nominal} [list CLKFBOUT_MULT_F 8 DIVCLK_DIVIDE 1 CLKOUT0_DIVIDE_F $::divisor] {
        set v [get_property $param $mmcm]
        if {abs(double($v)-$nominal)>0.00001} {error "Unexpected $param value $v"}
    }
    return [list $master $t $src $ref $t0]
}

proc load_checkpoint {dcp arm} {
    if {[version -short] ne "2023.2"} {error "Unexpected tool version"}
    set_param general.maxThreads 4
    set_param logicopt.enableBUFGinsertHFN 0
    set_param place.ultrathreadsUsed 0
    set_param route.sllAssign.enableILPBasedSllAssignment 0
    set_param ips.enableSLRParameter 2
    open_checkpoint $dcp
    set top [current_design]
    if {[get_property PART $top] ne "xcu250-figd2104-2L-e"} {error "Wrong part"}
    set ::rp [one [get_cells -quiet level0_i/level1/level1_i/ulp] ULP]
    set ::cu [one [get_cells -quiet "$::rp/openbpu4_xrt_1/inst"] kernel]
    set ::pblock [one [get_pblocks -quiet pblock_dynamic_region] region]
    set f [open checkpoint.tsv w]
    foreach {obj attrs} [list $::rp {HD.RECONFIGURABLE PBLOCK} $::cu {DONT_PARTITION SDX_KERNEL USER_SLR_ASSIGNMENT PBLOCK} $::pblock {IS_SOFT CONTAIN_ROUTING EXCLUDE_PLACEMENT}] {
        foreach key $attrs {puts $f "$obj\t$key\t[get_property -quiet $key $obj]"}
    }
    foreach pb [get_pblocks -quiet pblock_dynamic_SLR*] {
        foreach key {PARENT IS_SOFT CONTAIN_ROUTING EXCLUDE_PLACEMENT} {puts $f "$pb\t$key\t[get_property -quiet $key $pb]"}
    }
    set ::cores [dict create]
    foreach c [get_cells -quiet -hier -filter {REF_NAME =~ openbpu4_core_top* || ORIG_REF_NAME =~ openbpu4_core_top*}] {
        if {[string first "$::cu/" $c] || ![regexp {gen_core\[([01])\]\.core$} $c -> idx]} {error "Unexpected core $c"}
        if {[dict exists $::cores $idx]} {error "Duplicate core $idx"}
        dict set ::cores $idx $c
        puts $f "core$idx\t$c\t[get_property -quiet USER_SLR_ASSIGNMENT $c]"
    }
    if {[lsort [dict keys $::cores]] ne {0 1}} {error "Incomplete cores"}
    set ::l2 [one [get_cells -quiet -hier -filter {REF_NAME =~ openbpu4_l2_cache* || ORIG_REF_NAME =~ openbpu4_l2_cache*}] L2]
    if {[string first "$::cu/" $::l2]} {error "Unexpected L2"}
    set fold [get_cells -quiet -hier -filter {REF_NAME =~ openbpu4_fold_engine* || ORIG_REF_NAME =~ openbpu4_fold_engine*}]
    puts $f "L2\t$::l2\t[get_property -quiet USER_SLR_ASSIGNMENT $::l2]"
    puts $f "fold\t[llength $fold]\t$fold"
    if {[llength $fold] != ($arm eq "andante" ? 2 : 0)} {error "Check arm"}
    set ::clockPin [one [get_pins -quiet $::rp/plp_s_aclk_ctrl_00] clock_pin]
    set ::control [one [get_clocks -quiet -of_objects $::clockPin] shell_clock]
    if {abs([get_property PERIOD $::control]-20.0)>0.0001} {error "Changed shell clock"}
    set ::kernelPin [one [get_pins -quiet $::rp/openbpu4_xrt_1/ap_clk] kernel_pin]
    set ::clk [one [get_clocks -quiet -of_objects $::kernelPin] kernel_clock]
    if {$::control eq $::clk} {error "CU did not switch to its own clock"}
    foreach {nm wanted} {pcie_ip_user_clk 4.000 clk_kernel_00_unbuffered_net 3.333 clk_kernel_01_unbuffered_net 2.000} {
        set measured [get_property PERIOD [one [get_clocks -quiet $nm] $nm]]
        if {abs($measured-$wanted)>0.0001} {error "Platform clock changed $nm $measured"}
        puts $f "platform\t$nm\t$measured"
    }
    puts $f "control\t$::control\t[get_property PERIOD $::control]"
    puts $f "reference\t[join [check_ucs_reference $::clk] \t]"
    puts $f "source\t[get_property SOURCE_PINS $::clk]"
    puts $f "clock\t$::clk\t[get_property PERIOD $::clk]"
    close $f
    if {![get_property HD.RECONFIGURABLE $::rp] || [get_property IS_SOFT $::pblock] ||
       ![get_property EXCLUDE_PLACEMENT $::pblock] || ![get_property CONTAIN_ROUTING $::pblock]} {error "Broken RP boundary"}
    check_ucs_reference $::clk
}

# Vivado 2023.2 can reload a dynamic child Pblock with default flags.
# Replay exactly the child settings in the matched U250 platform post-opt
# hook (CR-1038346). Never replay the pre-opt netlist edits or change the RP.
proc restore_children {} {
    set hook [file join $::platform tcl_hooks postopt.tcl]
    set locked [file join $::platform hw_bb_locked.dcp]
    if {[lindex [exec sha256sum $locked] 0] ne "37cf15318131277ede0d02c934670474127221c03103ab9b8b4278de9078ce43"} {
        error "Unexpected U250 locked checkpoint"
    }
    if {[lindex [exec sha256sum $hook] 0] ne "791ba613d872ee6c8d21e0cab831ab621980bed4ec75f086b739e06bc957245a"} {error "Wrong platform"}
    set fh [open $hook r]
    set text [split [read $fh] "\n"]
    close $fh
    set fh [open restore.tsv w]
    foreach slr {0 1 2 3} {
        set nm pblock_dynamic_SLR$slr
        set child [one [get_pblocks $nm] $nm]
        if {[get_property PARENT $child] ne $::pblock} {error "Not an RP child"}
        foreach key {CONTAIN_ROUTING EXCLUDE_PLACEMENT} {
            set old [get_property $key $child]
            set line [format {set_property %s 0 [get_pblocks %s]} $key $nm]
            if {$line ni $text} {error "Missing expected platform setting $line"}
            if {$old} {set_property $key 0 $child}
            set new [get_property $key $child]
            puts $fh "$nm\t$key\t$old\t$new"
            if {$new} {error "Could not restore $nm $key"}
        }
    }
    close $fh
}
proc guide_pipeline {} {
    set f [open pipeline.tsv w]
    set ::bridges [dict create]
    foreach bus {data_h2c ctrl_user} {
        set rs [format {%s/ip_rs_axi_%s_03/inst} $::rp $bus]
        foreach ch {aw ar w r b} {
            set dir [expr {$ch in {b r} ? "resp" : "fwd"}]
            foreach {role slr} {master SLR2 slave SLR3} {
                set nm [format {%s/%s15.%s_multi/dual_slr.%s.slr_%s} $rs $ch $ch $dir $role]
                set cell [one [get_cells -quiet $nm] "register slice $nm"]
                set prev [get_property -quiet USER_SLR_ASSIGNMENT $cell]
                if {$prev ni [list "" $slr]} {error "Conflicting hint on $cell"}
                set_property USER_SLR_ASSIGNMENT $slr $cell
                if {[get_property USER_SLR_ASSIGNMENT $cell] ne $slr} {error "Pipeline hint failed"}
                dict set ::bridges $bus/$ch/$role $cell
                puts $f "$cell\t[get_property -quiet PBLOCK $cell]\t$prev\t$slr"
            }
        }
    }
    close $f
}

# Keep the platform RP and the two PCIe AXI slices. The kernel partitioner
# owns all internal SLR choices, including descendants of each core.
proc automatic_partition {} {
    set facts [open hints.tsv w]
    if {![string is true -strict [get_property SDX_KERNEL $::cu]] ||
        [get_property -quiet HD.RECONFIGURABLE $::cu] eq "1" ||
        [get_property PBLOCK $::cu] ne $::pblock} {error "Unexpected CU or partition"}
    set was [get_property DONT_PARTITION $::cu]
    set_property DONT_PARTITION false $::cu
    set now [get_property DONT_PARTITION $::cu]
    if {![string is false -strict $now]} {error "CU still locked"}
    puts $facts "kernel\t$::cu\tSDX_KERNEL\t[get_property SDX_KERNEL $::cu]"
    puts $facts "DONT_PARTITION\t$was\t$now"
    set boundary [get_cells -quiet $::rp/openbpu4_xrt_1]
    one $boundary top
    current_instance $boundary
    set count [llength [get_cells -quiet -hier]]
    if {$count<100000} {error "Kernel inventory is too small"}
    puts $facts "descendants\t$count"
    foreach pass {before after} {
        set n 0
        foreach obj [concat [list $boundary] [get_cells -quiet -hier -filter {USER_SLR_ASSIGNMENT != ""}]] {
            set val [get_property -quiet USER_SLR_ASSIGNMENT $obj]
            if {$val eq ""} {continue}
            incr n
            if {$pass eq "after"} {error "Residual SLR assignment on $obj"}
            puts $facts "cleared\t$obj\t$val"
            reset_property USER_SLR_ASSIGNMENT $obj
        }
        puts $facts "$pass\t$n"
    }
    current_instance
    foreach obj [list $::cu $::l2 [dict get $::cores 0] [dict get $::cores 1]] {
        if {[get_property -quiet USER_SLR_ASSIGNMENT $obj] ne ""} {error "Pinned object $obj"}
        puts $facts "free\t$obj\t[get_property -quiet PBLOCK $obj]"
    }
    if {[dict size $::bridges]!=20} {error "PCIe placement group lost"}
    dict for {key obj} $::bridges {
        if {[get_property USER_SLR_ASSIGNMENT $obj] ne ([string match */master $key] ? "SLR2" : "SLR3")} {error "Changed PCIe hint $key"}
    }
    if {![get_property HD.RECONFIGURABLE $::rp] || [get_property IS_SOFT $::pblock] ||
        ![get_property EXCLUDE_PLACEMENT $::pblock] || ![get_property CONTAIN_ROUTING $::pblock]} {error "RP integrity check failed"}
    close $facts
}
