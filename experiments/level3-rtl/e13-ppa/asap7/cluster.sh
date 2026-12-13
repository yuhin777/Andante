#!/usr/bin/env bash
# One empty working directory per netlist. Input files are immutable.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
mapped=${1:?mapped report directory}
lib=${2:?ASAP7 NLDM directory}
model=${3:?Modified NeuroSim result directory}
shift 3
(( $# >= 1 ))
export PERIOD_PS=${PERIOD_PS:-5000}
cp "$mapped"/{top,area.json} .
python3 -B "$here/logic.py" "$mapped" "$lib" reports --buffered netlist.v
sha256sum netlist.v area.json >reports/buffered.sha256
sha256sum "$@" "$model/costs.json" >reports/sample.sha256
python3 -B "$here/annotate.py" "$mapped" reports --shared --period-ps "$PERIOD_PS" \
    --prefix "${SAMPLE_PREFIX:-}" "$@"
"$here/timing.sh" --costs "$model/costs.json"
