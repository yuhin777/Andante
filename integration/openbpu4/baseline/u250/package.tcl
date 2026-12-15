# Run in batch mode from the repository root. The AXI-Lite controller owns
# launch and completion, so software accesses this kernel through xrt::ip.
set top openbpu4_xrt
set enabled 0
if {[info exists ::env(ENABLE_IDX)]} { set enabled $::env(ENABLE_IDX) }
if {$enabled ni {0 1}} { error "ENABLE_IDX must be 0 or 1" }
set folded 0
if {[info exists ::env(ENABLE_FOLD)]} { set folded $::env(ENABLE_FOLD) }
if {$folded ni {0 1} || ($folded && $enabled)} { error "Invalid Indexer configuration" }
set build [file normalize $::env(OB4_BUILD)]
set out [file join $build u250_ip]
set ip [file join $out ip]
file mkdir $out
create_project -force $top [file join $out project] -part xcu250-figd2104-2L-e
set files [list [file join $build VortexFPU.sv]]
set src [open rtl/openbpu4/baseline/files.f r]
while {[gets $src line] >= 0} {
    if {[string trim $line] ne ""} { lappend files [string trim $line] }
}
close $src
add_files -norecurse $files
add_files -fileset constrs_1 -norecurse integration/openbpu4/baseline/u250/synth.xdc
set_property used_in_implementation false [get_files -of_objects [get_filesets constrs_1] *synth.xdc]
set_property top $top [current_fileset]
set_property generic [list ENABLE_IDX=$enabled ENABLE_FOLD=$folded] [current_fileset]
update_compile_order -fileset sources_1
ipx::package_project -root_dir $ip -vendor andante.org -library rtl \
    -taxonomy /KernelIP -import_files -set_current true
set core [ipx::current_core]
set_property name $top $core
# Vitis instantiates the packaged model. A fileset override alone does
# not propagate into the kernel IP that v++ links.
foreach {name setting} [list ENABLE_IDX $enabled ENABLE_FOLD $folded] {
    set feature [ipx::get_user_parameters $name -of_objects $core]
    set model [ipx::get_hdl_parameters $name -of_objects $core]
    if {[llength $feature] != 1 || [llength $model] != 1} {
        error "Missing packaged $name parameter"
    }
    foreach param [list $feature $model] {
        set value $setting
        if {[get_property value_format $param] eq "bitString"} {
            set value [format {"%d"} $setting]
        }
        set_property value $value $param
    }
}
set_property sdx_kernel true $core
set_property sdx_kernel_type rtl $core
set_property supported_families {} $core
set_property auto_family_support_level level_2 $core
foreach bus {s_axi_control m_axi_gmem} {
    if {[llength [ipx::get_bus_interfaces $bus -of_objects $core]] != 1} {
        error "Expected one inferred $bus interface"
    }
    ipx::associate_bus_interfaces -busif $bus -clock ap_clk $core
}
set ctrl [ipx::get_bus_interfaces s_axi_control -of_objects $core]
set mmap [ipx::get_memory_maps s_axi_control -of_objects $core]
if {![llength $mmap]} { set mmap [ipx::add_memory_map s_axi_control $core] }
set_property slave_memory_map_ref s_axi_control $ctrl
set block [ipx::get_address_blocks -of_objects $mmap]
if {![llength $block]} { set block [ipx::add_address_block regs $mmap] }
set_property range 4096 $block
set_property width 32 $block
set_property usage register $block
foreach {name offset bits} {
    CONTROL 0x00 32 code_buffer 0x10 64 data_buffer 0x18 64 ddr_bytes 0x20 64
    expected_ctas_per_core 0x28 32 timeout_cycles 0x30 64 first_error 0x38 32
    drain_status 0x3c 32 error_address 0x40 64 elapsed_cycles 0x48 64
    l2_hits 0x50 32 l2_misses 0x54 32 tma_hits 0x58 32 l1d_hits 0x5c 32
    releases 0x60 32 engines_idle 0x64 32
} {
    set reg [ipx::add_register $name $block]
    set_property address_offset $offset $reg
    set_property size $bits $reg
    if {$name in {code_buffer data_buffer}} {
        set param [ipx::add_register_parameter ASSOCIATED_BUSIF $reg]
        set_property value m_axi_gmem $param
    }
}
proc readonly_reg {block name offset bits} {
    set reg [ipx::add_register $name $block]
    set_property address_offset $offset $reg
    set_property size $bits $reg
    set_property access read-only $reg
}
if {$enabled} {
    readonly_reg $block idx_cookie 0x68 32
    readonly_reg $block idx_location 0x6c 32
} elseif {$folded} {
    set reg [ipx::add_register scan_rows $block]
    set_property address_offset 0x2c $reg
    set_property size 32 $reg
    readonly_reg $block tile_row 0x68 32
    readonly_reg $block id_head 0x6c 32
}
if {$enabled || $folded} {
    set i 0
    foreach field {hit_l1d hit_tma hit_idx miss_l1d miss_tma miss_idx join_l1d join_tma
                   join_idx installs extra_grants read_bytes write_bytes} {
        readonly_reg $block l2_$field [expr {0x800 + 8*$i}] 64
        incr i
    }
}
for {set c 0} {$c < 2} {incr c} {
    set i 0
    foreach field {releases copies bursts lines mma wide fp4 d_words flips commits expected_bytes
                   waits tests smem_fences gmem_fences tma_mma mma_window mma_to_store} {
        set offset [expr {0x100 + 0x100*$c + 4*$i}]
        readonly_reg $block core${c}_run_$field $offset 32
        readonly_reg $block core${c}_last_$field [expr {$offset + 0x80}] 32
        incr i
    }
    if {!$enabled} continue
    set i 0
    foreach field {accept reject requests replies request_bytes reply_bytes k64 useful native_k16
                   native_k64 overlap groups regions winners grants acks arrivals no_tag l2_wait
                   missing native_priority sink smem no_slot admit first_key last_key first_dot
                   last_dot last_close last_merge last_grant last_ack wake} {
        set offset [expr {0x400 + 0x200*$c + 8*$i}]
        if {$i < 24} { readonly_reg $block idx${c}_run_$field $offset 64 }
        readonly_reg $block idx${c}_last_$field [expr {$offset + 0xc0}] 64
        incr i
    }
}
ipx::create_xgui_files $core
ipx::update_checksums $core
ipx::check_integrity -kernel $core
ipx::save_core $core
close_project
package_xo -force -kernel_name $top -ctrl_protocol user_managed \
    -xo_path [file join $out $top.xo] -ip_directory $ip \
    -output_kernel_xml [file join $out kernel.xml]
