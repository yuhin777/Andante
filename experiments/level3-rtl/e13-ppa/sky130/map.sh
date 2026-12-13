#!/usr/bin/env bash
# Internal ORFS image entry point. Preserve hierarchy for module accounting.
set -euo pipefail
target=$1
here=experiments/level3-rtl/e13-ppa/sky130
out=reports/$target
tools=/OpenROAD-flow-scripts/tools/install
export TYPE=$target PLATFORM=/OpenROAD-flow-scripts/flow/platforms
export LIB=$PLATFORM/sky130hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib
export OUT=$out
yosys=$tools/yosys
top=openbpu4_cluster_top
args=""
src="-f rtl/openbpu4/baseline/files.f"
case "$target" in
    native|folded|engine)
        src="build/bound/macros.v -f build/bound/files.f"
        fold=0
        if [[ $target == folded ]]; then fold=1; fi
        args="-G NUM_CORES=2 -G DOT_P=2 -G L2_BYTES=131072 -G ENABLE_IDX=0 -G ENABLE_FOLD=$fold"
        if [[ $target == engine ]]; then top=openbpu4_fold_engine; args=""; fi
        sha256sum build/bound/*.* >"$out/binding.sha256"
        ;;
    control) top=openbpu4_fold_ctrl ;;
    dot) top=openbpu4_tc_dot_array; args="-G DOT_P=2" ;;
    *) exit 2 ;;
esac
export TOP=$top
echo "$top" >"$out/top"
sha256sum "$LIB" "$PLATFORM"/sky130ram/*/*.lib build/VortexFPU.sv >"$out/inputs.sha256"
"$yosys/bin/yosys" -V
"$tools/OpenROAD/bin/openroad" -version
cover=""
if [[ ${MAP_MUX4:-0} == 1 ]]; then
    [[ $target == native || $target == folded ]] || exit 2
    cover="muxcover -mux4 -nodecode -nopartial openbpu4_simt_core* openbpu4_l2_cache*
techmap -map $here/mux4.v openbpu4_simt_core* openbpu4_l2_cache*
select -assert-none t:\$_MUX4_
select -assert-any t:sky130_fd_sc_hd__mux4_1"
fi
cat >"$out/map.ys" <<YOSYS
read_slang --best-effort-hierarchy --top $top $args -DSYNTHESIS build/VortexFPU.sv $src
hierarchy -check -top $top
synth -noshare -noabc -top $top -run begin:fine
check -assert
stat
write_rtlil build/pre.il
synth -noshare -noabc -top $top -run fine:
check -assert
dfflibmap -liberty $LIB
$cover
abc -fast -liberty $LIB
clean
read_liberty -lib -ignore_miss_func $LIB
check -mapped -assert
tee -o $out/area.txt stat -liberty $LIB -top $top
tee -o $out/area.json stat -json -liberty $LIB -top $top
write_verilog -noattr -noexpr -nohex -nodec -simple-lhs build/netlist.v
YOSYS
# Optional physical copy avoids parsing millions of gates back into the RTL
# frontend. Report the original and tie-inserted area separately.
if [[ ${EMIT_LAYOUT:-0} == 1 ]]; then
    cat >>"$out/map.ys" <<YOSYS
# Drop unused public aliases before insbuf turns dangling alias bits
# into physical sinks. Preserve all module ports and check both copies.
clean -purge
check -mapped -assert
hilomap -hicell sky130_fd_sc_hd__conb_1 HI -locell sky130_fd_sc_hd__conb_1 LO
insbuf -buf sky130_fd_sc_hd__buf_4 A X
clean -purge
check -mapped -assert
tee -o $out/layout-area.json stat -json -liberty $LIB -top $top
write_verilog -noattr -noexpr -nohex -nodec -simple-lhs build/layout.v
YOSYS
fi
"$yosys/bin/yosys" -m "$yosys/share/yosys/plugins/slang.so" -Q -s "$out/map.ys" >"$out/map.log" 2>&1 || {
    tail -40 "$out/map.log"; exit 1
}
gzip -1 "$out/map.log"
sha256sum build/netlist.v >"$out/netlist.sha256"
gzip -1c build/netlist.v >"$out/netlist.v.gz"
if [[ ${EMIT_LAYOUT:-0} == 1 ]]; then
    sha256sum build/layout.v >"$out/layout.sha256"
    gzip -1c build/layout.v >"$out/layout.v.gz"
fi
if [[ ${MAP_ONLY:-0} == 1 ]]; then exit 0; fi
"$tools/OpenROAD/bin/sta" -no_init -exit "$here/timing.tcl" >"$out/sta.log" 2>&1 || {
    tail -40 "$out/sta.log"; exit 1
}
tail -30 "$out/sta.log"
