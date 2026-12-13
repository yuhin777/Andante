#!/usr/bin/env bash
# Re-link each preserved digital hierarchy with identical standalone I/O assumptions.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
mkdir -p reports
# Escaped module names containing literal brackets can be linked as
# children but fail in link_design. Only rename the slice type token.
python3 - <<'PYTHON'
from pathlib import Path
old = b"openbpu4_fold_score_slice$openbpu4_fold_engine.scorer.g_slice[0].slice "
new = b"openbpu4_slice_probe "
source = Path("netlist.v").read_bytes()
result = source.replace(old, new)
if source.count(old) != 2 or result.replace(new, old) != source:
    raise ValueError("Cannot prove a reversible module type rename")
Path("reports/blocks.v").write_bytes(result)
PYTHON
sha256sum netlist.v reports/blocks.v >reports/alias.sha256
sed 's,^read_verilog netlist.v,read_verilog reports/blocks.v,; /^source reports\/banks.tcl/,$d' "$here/timing.tcl" > reports/block.tcl
echo 'report_power -digits 9 > reports/default.power' >>reports/block.tcl
image=$(docker image inspect --format '{{.Id}}' "${ORFS_IMAGE:-openroad/orfs:latest}")
echo "$image" >reports/image
cpus=$(awk '/Cpus_allowed_list/ {print $2}' /proc/self/status)
export PERIOD_PS=${PERIOD_PS:-5000}
for entry in 'fetch openbpu4_fold_fetch fetch' 'score openbpu4_fold_score scorer' \
             'slice openbpu4_fold_score_slice scorer.g_slice[0].slice' \
             'lower openbpu4_fold_score_k64 scorer.low' 'upper openbpu4_fold_score_k64 scorer.high' \
             'mul VX_fma_unit_rtl scorer.mul_fma' 'add VX_fma_unit_rtl scorer.acc_add' \
             'select openbpu4_fold_select selector'; do
    read -r id kind inst <<<"$entry"
    export TOP="${kind}\$openbpu4_fold_engine.$inst"
    if [[ $id == slice ]]; then export TOP=openbpu4_slice_probe; fi
    mkdir "reports/$id"
    echo "$TOP" >"reports/$id/top"
    docker run --rm --network none --cpuset-cpus "$cpus" -u "$(id -u):$(id -g)" \
        --memory=1g --memory-swap=2g \
        -v "$PWD:/design" -w /design --entrypoint /OpenROAD-flow-scripts/tools/install/OpenROAD/bin/sta \
        -e TOP -e PERIOD_PS "$image" -no_init -exit reports/block.tcl >"reports/$id/sta.log" 2>&1 || {
        tail -20 "reports/$id/sta.log"; exit 1
    }
    grep -q 'slack (' reports/max.rpt
    mv reports/*.rpt reports/default.power "reports/$id/"
    echo "$id"; tail -4 "reports/$id/sta.log"
done
