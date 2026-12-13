#!/usr/bin/env bash
# Run inside ORFS after an isolated engine power.sh pass with BUFFER=1.
# The same input netlist and SAIF files are used for every point.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
TOP=$(cat top)
export TOP
[[ $TOP == openbpu4_fold_engine && -s power/buffers.json ]]
sta=/OpenROAD-flow-scripts/tools/install/OpenROAD/bin/sta
sha256sum -c power/inputs.sha256
orig=$PWD
mkdir isolated
cd isolated
python3 -B "$here/engine_inputs.py" ../netlist.v netlist.v "$@" >transform.json
sha256sum netlist.v >netlist.sha256
cp "$orig"/*.saif .
for ns in ${PERIODS:-7.00 7.10 7.12 7.13 7.65 7.66 7.67 7.70 8.00 10.00}; do
    [[ $ns =~ ^[0-9]+([.][0-9]+)?$ ]]
    export OUT=$ns PERIOD_NS=$ns
    mkdir "$OUT"
    "$sta" -no_init -exit "$here/engine_paths.tcl" >"$OUT/sta.log" 2>&1 || {
        tail -20 "$OUT/sta.log"; exit 1
    }
    echo "Period $ns ns"
    grep 'worst slack' "$OUT/sta.log"
done
# Re-run the activity pass only at the original SAIF period.
mkdir power
PERIOD_PS=$(python3 -c 'import json,glob
periods = {json.load(open(f))["period_ps"] for f in glob.glob("../power/*.sample")}
assert len(periods) == 1
print(periods.pop())')
export PERIOD_PS
"$sta" -no_init -exit "$here/../activity/power.tcl" >power/sta.log 2>&1 || {
    tail -20 power/sta.log; exit 1
}
gzip -1 power/annotated.rpt
python3 - <<'PY'
from pathlib import Path
import gzip
import json

def pins(p):
    return sorted(row for row in gzip.open(p, "rt") if row.startswith(" saif "))

def coverage(p):
    return {k: int(n) for k, n in (row.split() for row in p.read_text().splitlines() if row.strip())}

cells = json.loads(Path("transform.json").read_text())["count"]
base = Path("../power")
trial = Path("power")
old = pins(base / "annotated.rpt.gz")
if not old or old != pins(trial / "annotated.rpt.gz"):
    raise ValueError("Changed SAIF pin names")
for saif in Path(".").glob("*.saif"):
    name = saif.with_suffix(".coverage")
    expected = coverage(base / name)
    expected["unannotated"] += 2 * cells
    if coverage(trial / name) != expected:
        raise ValueError(f"Changed activity coverage for {name}")
print(f"Matched {len(old)} direct SAIF pins with {cells} additional buffers")
PY
