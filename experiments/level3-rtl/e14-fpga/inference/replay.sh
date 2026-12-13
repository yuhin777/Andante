#!/usr/bin/env bash
# Replay a standalone engine checkpoint with Icarus and the Xilinx Unisim sources.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
netlist=$(realpath "$1")
models=$(realpath "$2")
unisim=$(realpath "$3")
reference=$(realpath "$4")
mkdir "$5"
cd "$5"
test -s "$reference"
sha256sum "$netlist" "$here/../engine_binding.sv" "$reference" >inputs.sha256
# Icarus 12 can report a known concatenation as unknown. Reduction XOR
# returns X for any X or Z bit. Adapt only this expression in scratch.
python3 - "$here/../engine_binding.sv" <<'PY'
from pathlib import Path
import sys
source = Path(sys.argv[1]).read_text()
old = "$isunknown({busy_o,rd_valid_o,wr_valid_o})"
if source.count(old) != 1:
    raise ValueError("Unexpected control check in engine_binding")
Path("icarus_binding.sv").write_text(source.replace(old, "((^{busy_o,rd_valid_o,wr_valid_o}) === 1'bx)"))
PY
iverilog -g2012 -s engine_binding -s glbl -Mmodule=modules.txt \
    -y "$unisim/unisims" -o engine.vvp "$unisim/glbl.v" \
    "$models/simlib.v" "$models/simcells.v" "$netlist" \
    icarus_binding.sv >compile.log 2>&1 || { tail -35 compile.log; exit 1; }
grep -Eq '/unisims/RAMB(18|36)E2\.v$' modules.txt
while IFS= read -r file; do sha256sum "$file"; done <modules.txt >modules.sha256
vvp engine.vvp 2>&1 | tee sim.log
grep -q 'PASS engine binding' sim.log
if grep -Ei '(error|warning|fatal):' sim.log; then exit 1; fi
cmp "$reference" engine.trace
sha256sum engine.trace
