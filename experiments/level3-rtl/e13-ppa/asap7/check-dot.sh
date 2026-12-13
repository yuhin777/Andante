#!/usr/bin/env bash
# Run in an empty directory with the block report from blocks.sh.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
rtl=${1:?path to the frozen openbpu4_fold_score.sv}
blocks=${2:?block report directory}
lib=${3:?ASAP7 NLDM directory}
mkdir reports
cp "$blocks"/{blocks.v,interface.lib} reports/
python3 -B "$here/dot.py" "$rtl" reports/blocks.v "$lib" |tee reports/check
sha256sum *.saif *.hex test.sv "$rtl" reports/blocks.v >reports/input.sha256
cp *.hex reports/
gzip -1c test.sv >reports/test.sv.gz
sed -e 's,^read_verilog netlist.v,read_verilog reports/blocks.v,' \
    -e '/^source reports/,/^foreach file/{ /^foreach file/!d; }' "$here/timing.tcl" >reports/probe.tcl
image=$(docker image inspect --format '{{.Id}}' "${ORFS_IMAGE:-openroad/orfs:latest}")
echo "$image" >reports/image
cpus=$(awk '/Cpus_allowed_list/ {print $2}' /proc/self/status)
docker run --rm --network none --cpuset-cpus "$cpus" -u "$(id -u):$(id -g)" \
    --memory=1g --memory-swap=2g -v "$PWD:/design" -w /design \
    --entrypoint /OpenROAD-flow-scripts/tools/install/OpenROAD/bin/sta \
    -e TOP=openbpu4_slice_probe -e PERIOD_PS=5000 "$image" -no_init -exit reports/probe.tcl \
    >reports/sta.log 2>&1 || { tail -n 10 reports/sta.log; exit 1; }
gzip -1 *.saif
mv *.saif.gz reports/
grep -E '^Total ' reports/*.power
