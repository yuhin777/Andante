#!/usr/bin/env bash
# Prepare once, then run the STA process separately if memory is constrained.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
TOP=$(cat top)
export TOP PERIOD_PS=${PERIOD_PS:-100000}
mkdir power
if [[ ${BUFFER:-0} == 1 ]]; then
    lib=${LIB:-/OpenROAD-flow-scripts/flow/platforms/sky130hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib}
    python3 -B "${BUFFER_SCRIPT:-$here/../sky130/buffer.py}" netlist.v.gz netlist.v \
        --lib "$lib" --report power/buffers.json
else
    gzip -dc netlist.v.gz >netlist.v
fi
sha256sum netlist.v area.json *.txt.gz >power/inputs.sha256
python3 -B "$here/drivers.py" netlist.v area.json "$TOP" pins.tsv >power/driver_counts
sha256sum pins.tsv >>power/inputs.sha256
for f in *.txt.gz; do
    n=${f%.txt.gz}
    python3 "$here/saif.py" "$f" area.json "$n.saif" --top "$TOP" --period-ps "$PERIOD_PS" \
        --drivers pins.tsv --prefix "${PREFIX:-}" >"power/$n.sample"
    sha256sum "$n.saif" >>power/inputs.sha256
    echo "$n $(cat "power/$n.sample")"
done
