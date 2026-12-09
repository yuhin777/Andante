#!/usr/bin/env bash
# Run representative synthesis checks inside the ORFS image (ICT server 32 by default; fall back to RTX 5080 if unreachable, unless another server is specified).
set -euo pipefail
repo=$(cd "$(dirname "$0")/../.." && pwd)
cd "$repo"
out=${ALLEGRO_BUILD_DIR:-"$repo/build/regression"}/synthesis
mkdir -p "$out"
tools_dir=/OpenROAD-flow-scripts/tools/install/yosys
run_yosys() {
    docker run --rm -v "$repo:/design:ro" -w /design --entrypoint "$tools_dir/bin/yosys" openroad/orfs:latest \
        -m "$tools_dir/share/yosys/plugins/slang.so" -Q -p "$1"
}
top=blackwell_async_subsystem_top
run_yosys "read_slang --ast-compilation-only -DSYNTHESIS --top $top -f rtl/allegro/files.f" >"$out/$top.elaboration.log"
echo "PASS SystemVerilog elaboration $top"
# Lower the integration logic independently of the three large subsystems.
blackboxes="--blackboxed-module blackwell_tc_mma_engine --blackboxed-module blackwell_tmem_subsystem --blackboxed-module blackwell_smem_subsystem"
run_yosys "read_slang -DSYNTHESIS $blackboxes --top $top -f rtl/allegro/files.f; hierarchy -check -top $top; stat" >"$out/$top.lowering.log"
echo "PASS RTLIL lowering of top-level integration logic"
module=blackwell_tc_scale_b_snapshot
run_yosys "read_slang -DSYNTHESIS --top $module -f rtl/allegro/files.f; hierarchy -check -top $module; stat" >"$out/$module.lowering.log"
echo "PASS RTLIL lowering $module"
for module in blackwell_fifo blackwell_banked_sram blackwell_tc_async_completion blackwell_tc_completion_tracker blackwell_int8_dot; do
    run_yosys "read_slang -DSYNTHESIS --top $module -f rtl/allegro/files.f; synth -top $module; check -assert; stat" >"$out/$module.log"
    echo "PASS synthesis $module"
done

vbw_top=vbw_subsystem_top
run_yosys "read_slang --ast-compilation-only -DSYNTHESIS --top $vbw_top -f rtl/vortex_blackwell/files.f" >"$out/$vbw_top.elaboration.log"
echo "PASS SystemVerilog elaboration $vbw_top"
vbw_blackboxes="--blackboxed-module blackwell_banked_sram --blackboxed-module blackwell_fp_dot_lane --blackboxed-module blackwell_fp4_dot"
run_yosys "read_slang -DSYNTHESIS $vbw_blackboxes --top $vbw_top -f rtl/vortex_blackwell/files.f; hierarchy -check -top $vbw_top; stat" >"$out/$vbw_top.lowering.log"
echo "PASS RTLIL lowering $vbw_top"
run_yosys "read_slang -DSYNTHESIS --top vbw_operand_buffers -f rtl/vortex_blackwell/files.f; hierarchy -check -top vbw_operand_buffers; check -assert; stat" >"$out/vbw_operand_buffers.lowering.log"
echo "PASS RTLIL lowering vbw_operand_buffers"
for module in vbw_cmd_queue vbw_dep_tracker vbw_d_writeback vbw_tmem_window; do
    run_yosys "read_slang -DSYNTHESIS --top $module -f rtl/vortex_blackwell/files.f; synth -top $module; check -assert; stat" >"$out/$module.log"
    echo "PASS synthesis $module"
done
run_yosys "read_slang -DSYNTHESIS --blackboxed-module blackwell_banked_sram --top vbw_tmem_partition -f rtl/vortex_blackwell/files.f; synth -top vbw_tmem_partition; check -assert; stat" >"$out/vbw_tmem_partition.log"
echo "PASS synthesis vbw_tmem_partition"
run_yosys "read_slang -DSYNTHESIS --blackboxed-module blackwell_fp_dot_lane --blackboxed-module blackwell_fp4_dot --top vbw_dot_array -f rtl/vortex_blackwell/files.f; synth -top vbw_dot_array; check -assert; stat" >"$out/vbw_dot_array.log"
echo "PASS synthesis vbw_dot_array"
