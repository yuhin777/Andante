#!/usr/bin/env bash
# In ORFS, prove the substitution against the technology's Liberty function.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
flow=/OpenROAD-flow-scripts
lib=$flow/flow/platforms/sky130hd/lib/sky130_fd_sc_hd__tt_025C_1v80.lib
sha256sum "$lib" "$here/mux4.v"
cat >tree.v <<'VERILOG'
module tree(input [63:0] data, input [5:0] index, output result);
    assign result = data[index];
endmodule
VERILOG
cat >verify.ys <<YS
read_verilog tree.v
synth -noabc -top tree
copy tree gold
muxcover -mux4 -nodecode -nopartial tree
techmap -map $here/mux4.v tree
select -assert-count 21 tree/t:sky130_fd_sc_hd__mux4_1
select -assert-none tree/t:\$_MUX4_
read_liberty -ignore_miss_func -ignore_miss_dir $lib
miter -equiv -flatten gold tree miter
hierarchy -check -top miter
opt_clean
sat -prove trigger 0 -verify -show-inputs miter
YS
"$flow/tools/install/yosys/bin/yosys" -Q -s verify.ys >verify.log 2>&1 || {
    tail -32 verify.log; exit 1
}
grep 'SAT proof finished' verify.log
