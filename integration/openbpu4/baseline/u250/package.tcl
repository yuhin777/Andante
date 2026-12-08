# Run in batch mode from the repository root. The AXI-Lite controller owns
# launch and completion, so software accesses this kernel through xrt::ip.
set top openbpu4_xrt
set build [file normalize $::env(OB4_BUILD)]
set out [file join $build u250_ip]
set ip [file join $out ip]
file mkdir $out
create_project -force $top [file join $out project] -part xcu250-figd2104-2L-e
set src [open rtl/openbpu4/baseline/files.f r]
while {[gets $src line] >= 0} {
    if {[string trim $line] ne ""} { add_files -norecurse [string trim $line] }
}
close $src
add_files -norecurse [file join $build OpenBPU4Float.v]
add_files -fileset constrs_1 -norecurse integration/openbpu4/baseline/u250/synth.xdc
set_property used_in_implementation false [get_files -of_objects [get_filesets constrs_1] *synth.xdc]
set_property top $top [current_fileset]
update_compile_order -fileset sources_1
ipx::package_project -root_dir $ip -vendor andante.org -library rtl \
    -taxonomy /KernelIP -import_files -set_current true
set core [ipx::current_core]
set_property name $top $core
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
    l2_hits 0x50 32 l2_misses 0x54 32 dxa_hits 0x58 32 l1d_hits 0x5c 32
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
ipx::create_xgui_files $core
ipx::update_checksums $core
ipx::check_integrity -kernel $core
ipx::save_core $core
close_project
package_xo -force -kernel_name $top -ctrl_protocol user_managed \
    -xo_path [file join $out $top.xo] -ip_directory $ip \
    -output_kernel_xml [file join $out kernel.xml]
