#!/usr/bin/env bash
# The cluster targets stop before FF expansion. Engine and XRT targets map all logic.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
target=$1
fpu=$(realpath "$2")
mkdir "$3"
out=$(realpath "$3")
cd "$here/../../../.."
top=openbpu4_cluster_top
params=""
case "$target" in
    engine) top=openbpu4_fold_engine ;;
    native|folded)
        fold=0
        if [[ $target == folded ]]; then fold=1; fi
        params="-G NUM_CORES=2 -G DOT_P=2 -G L2_BYTES=131072 -G ENABLE_IDX=0 -G ENABLE_FOLD=$fold"
        ;;
    xrt-native|xrt-folded)
        top=openbpu4_xrt
        fold=0
        if [[ $target == xrt-folded ]]; then fold=1; fi
        params="-G ENABLE_IDX=0 -G ENABLE_FOLD=$fold"
        ;;
    *) echo "Select engine, native, folded, xrt-native or xrt-folded" >&2; exit 2 ;;
esac
# Pass filenames to the Yosys script as single tokens.
[[ $out =~ ^[a-zA-Z0-9_./-]+$ && $fpu =~ ^[a-zA-Z0-9_./-]+$ ]] || exit 2
sha256sum "$fpu" "$here"/map.sh "$here"/report.py rtl/openbpu4/baseline/files.f >"$out/source.sha256"
xilinx="synth_xilinx -family xcup -uram -noiopad -noclkbuf -top $top"
cat >"$out/map.ys" <<YOSYS
read_slang --best-effort-hierarchy --top $top $params -DSYNTHESIS $fpu -f rtl/openbpu4/baseline/files.f
hierarchy -check -top $top
YOSYS
if [[ $target == engine ]]; then
    echo "$xilinx -run begin:map_memory" >>"$out/map.ys"
elif [[ $target == xrt-* ]]; then
    # Preserve Xilinx DSP mapping and the full ABC flow. The XRT wrapper
    # fixes NUM_CORES, DOT_P and L2_BYTES. Omit only the SAT share pass
    # from the xcup coarse stage to keep full-cluster runtime bounded.
    cat >>"$out/map.ys" <<YOSYS
$xilinx -run begin:coarse
techmap -map +/cmp2lut.v -map +/cmp2lcu.v -D LUT_WIDTH=6
alumacc
opt
memory -nomap
opt_clean
YOSYS
else
    # Match the coarse hierarchy audit and avoid SAT sharing on the large cluster.
    echo "synth -noshare -noabc -top $top -run begin:fine" >>"$out/map.ys"
    echo "$xilinx -run begin:prepare" >>"$out/map.ys"
fi
cat >>"$out/map.ys" <<YOSYS
check -assert
tee -q -o $out/before.il dump t:\$mem_v2
$xilinx -run map_memory:map_ffram
check -assert
tee -q -o $out/remaining.il dump t:\$mem_v2
tee -q -o $out/ram.il dump t:RAM* t:URAM*
tee -q -o $out/memory.json stat -json -top $top
YOSYS
if [[ $target == engine ]]; then
    echo "write_verilog -noattr $out/memory.v" >>"$out/map.ys"
fi
if [[ $target == engine || $target == xrt-* ]]; then
    cat >>"$out/map.ys" <<YOSYS
$xilinx -run map_ffram:
check -mapped -assert
tee -q -o $out/final.json stat -json -top $top
write_verilog -noattr $out/final.v
YOSYS
else
    echo "clean" >>"$out/map.ys"
fi
# Preserve the live parity connections. Older Yosys xcu templates can
# duplicate the lower input parity on 72-bit simple dual-port writes.
echo "tee -q -o $out/ram36.il dump t:RAMB36E2" >>"$out/map.ys"
"${YOSYS:-yosys}" -m "${SLANG:-slang}" -Q -s "$out/map.ys" >"$out/map.log" 2>&1 || {
    tail -35 "$out/map.log"; exit 1
}
tail -5 "$out/map.log"
python3 "$here/report.py" "$out"
