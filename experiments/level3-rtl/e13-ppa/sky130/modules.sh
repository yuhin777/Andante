#!/usr/bin/env bash
# Run inside ORFS with the standalone mapped engine in the working directory.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export PLATFORM=/OpenROAD-flow-scripts/flow/platforms
export LIB=$PLATFORM/sky130hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib
export PERIOD_NS=${PERIOD_NS:-100}
mkdir -p build module_reports
gzip -dc netlist.v.gz >build/netlist.v
sha256sum build/netlist.v
python3 - <<'PY' >module_reports/list
import json
from pathlib import Path

# OpenSTA interprets brackets in a module identifier as a bus. Give
# just those four module types simple aliases. Keep instances untouched.
path = Path("build/netlist.v")
netlist = path.read_text()
for name in json.load(open('area.json'))["modules"]:
    top = name.lstrip(chr(92))
    if top.startswith(("openbpu4_fold_", "VX_fma_unit_rtl$")):
        if "[" in top:
            label = "slice_" + top.split("[")[1].split("]")[0]
            spelling = chr(92) + top + " "
            if not top.startswith("openbpu4_fold_score_slice$") or netlist.count(spelling) != 2:
                raise ValueError(top)
            netlist = netlist.replace(spelling, label + " ")
            print(label)
        else:
            print(top)
path.write_text(netlist)
PY
sha256sum build/netlist.v
while read -r TOP; do
    export TOP
    OUT=module_reports/${TOP##*\$openbpu4_fold_engine.}
    export OUT
    mkdir "$OUT"
    echo "Module $TOP"
    /OpenROAD-flow-scripts/tools/install/OpenROAD/bin/sta -no_init -exit "$here/timing.tcl" \
        >"$OUT/sta.log" 2>&1 || { tail -30 "$OUT/sta.log"; exit 1; }
    tail -4 "$OUT/sta.log"
    grep -q 'worst slack max' "$OUT/sta.log"
done <module_reports/list
