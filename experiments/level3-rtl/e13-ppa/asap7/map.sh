#!/usr/bin/env bash
# Hierarchical digital synthesis. Logical SRAM leaves receive a separate model.
set -euo pipefail
cd "$(dirname "$0")/../../../.."
here=experiments/level3-rtl/e13-ppa/asap7
target=${1:?native, folded or engine}
out=reports/$target
top=openbpu4_cluster_top
case "$target" in
    native) fold=0 ;;
    folded) fold=1 ;;
    engine) top=openbpu4_fold_engine ;;
    *) exit 2 ;;
esac
if [[ ${2:-} != inside ]]; then
    export OB4_BUILD=$PWD/build
    mkdir -p "$out"
    integration/openbpu4/baseline/prepare-fpu.sh --if-needed
    python3 -B "$here/banks.py" --out build/bound
    cp build/bound/counts.json "$out/"
    sha256sum build/bound/* build/VortexFPU.sv >"$out/binding.sha256"
    image=$(docker image inspect --format '{{.Id}}' "${ORFS_IMAGE:-openroad/orfs:latest}")
    echo "$image" | tee "$out/image"
    cpus=$(awk '/Cpus_allowed_list/ {print $2}' /proc/self/status)
    exec docker run --rm --network none --cpuset-cpus "$cpus" -u "$(id -u):$(id -g)" \
        --memory="${MEMORY_LIMIT:-15g}" --memory-swap="${SWAP_LIMIT:-18g}" \
        -v "$PWD:/design" -w /design --entrypoint /bin/bash "$image" "$here/map.sh" "$target" inside
fi
tools=/OpenROAD-flow-scripts/tools/install
lib=/OpenROAD-flow-scripts/flow/platforms/asap7/lib/NLDM
yosys=$tools/yosys
args=""
if [[ $top == openbpu4_cluster_top ]]; then
    args="-G NUM_CORES=2 -G DOT_P=2 -G L2_BYTES=131072 -G ENABLE_IDX=0 -G ENABLE_FOLD=$fold"
fi
echo "$top" >"$out/top"
"$yosys/bin/yosys" -V
files=("$lib"/asap7sc7p5t_{AO,INVBUF,OA,SIMPLE,SEQ}_RVT_TT_nldm_2*.lib*)
[[ ${#files[@]} == 5 ]]
sha256sum "${files[@]}" "$yosys/bin/"{yosys,yosys-abc} "$yosys/share/yosys/plugins/slang.so" >"$out/inputs.sha256"
options=""
for f in "${files[@]}"; do
    view=build/$(basename "${f%.gz}")
    if [[ $f == *.gz ]]; then gzip -dc "$f" >"$view"; else cp "$f" "$view"; fi
    options+=" -liberty $view"
done
cat >"$out/map.ys" <<YOSYS
read_slang --best-effort-hierarchy --top $top $args -DSYNTHESIS -Ibuild/bound build/VortexFPU.sv build/bound/macros.v -f build/bound/files.f
hierarchy -check -top $top
synth -noshare -noabc -top $top -run begin:fine
check -assert
stat
synth -noshare -noabc -top $top -run fine:
check -assert
dfflibmap -liberty $view
abc -fast $options
clean
YOSYS
for f in build/*.lib; do
    echo "read_liberty -lib -ignore_miss_func $f" >>"$out/map.ys"
done
cat >>"$out/map.ys" <<YOSYS
check -mapped -assert
tee -o $out/area.txt stat $options -top $top
tee -o $out/area.json stat -json $options -top $top
write_verilog -noattr -noexpr -nohex -nodec -simple-lhs build/netlist.v
YOSYS
"$yosys/bin/yosys" -m "$yosys/share/yosys/plugins/slang.so" -Q -s "$out/map.ys" >"$out/map.log" 2>&1 || {
    tail -40 "$out/map.log"; exit 1
}
gzip -1 "$out/map.log"
sha256sum build/netlist.v >"$out/netlist.sha256"
gzip -1c build/netlist.v >"$out/netlist.v.gz"
tail -15 "$out/area.txt"
