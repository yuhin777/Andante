#!/usr/bin/env bash
# In a fresh directory with the mapped reports, RTL samples and optional costs.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
export TOP=$(cat top)
export PERIOD_PS=${PERIOD_PS:-5000}
image=$(docker image inspect --format '{{.Id}}' "${ORFS_IMAGE:-openroad/orfs:latest}")
mkdir -p reports
python3 -B "$here/interface.py" . reports "$@"
echo "$image" >reports/image
printf '%s\n' "$TOP" "$PERIOD_PS" >reports/settings
sha256sum netlist.v area.json reports/{interface.lib,banks.tcl} >reports/inputs.sha256
for f in *.saif; do
    if [[ -f $f ]]; then sha256sum "$f" >>reports/inputs.sha256; fi
done
cp "$here/timing.tcl" reports/
cpus=$(awk '/Cpus_allowed_list/ {print $2}' /proc/self/status)
docker run --rm --network none --cpuset-cpus "$cpus" -u "$(id -u):$(id -g)" \
    --memory="${MEMORY_LIMIT:-20g}" --memory-swap="${SWAP_LIMIT:-23g}" \
    -v "$PWD:/design" -w /design --entrypoint /OpenROAD-flow-scripts/tools/install/OpenROAD/bin/sta \
    -e TOP -e PERIOD_PS "$image" -no_init -exit reports/timing.tcl >reports/sta.log 2>&1 || {
    tail -40 reports/sta.log; exit 1
}
tail -30 reports/sta.log
for f in reports/{to,from}_*.rpt; do
    grep -q 'slack (' "$f" || { echo "Missing timing paths in $f"; exit 1; }
done
