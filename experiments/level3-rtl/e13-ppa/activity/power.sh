#!/usr/bin/env bash
# Inside ORFS. Supply paired area.json, top, netlist.v.gz and *.txt.gz samples.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
TOP=$(cat top)
export TOP PERIOD_PS=${PERIOD_PS:-100000}
if [[ ${1:-all} != analyze ]]; then
    bash "$here/prepare.sh"
fi
if [[ ${1:-all} == prepare ]]; then exit 0; fi
sha256sum -c power/inputs.sha256
/OpenROAD-flow-scripts/tools/install/OpenROAD/bin/sta -no_init -exit "$here/power.tcl" \
    >power/sta.log 2>&1 || { tail -30 power/sta.log; exit 1; }
tail -20 power/sta.log
gzip -1 power/annotated.rpt
for f in *.saif; do
    n=${f%.saif}
    cat "power/$n.coverage"
    grep '^Total' "power/$n.power"
done
