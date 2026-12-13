#!/usr/bin/env bash
# Functional-only cross-check on generated tests and unmodified Verilog views.
set -euo pipefail
mkdir -p evidence functional
cp catalog.json test.sv evidence/
sha256sum *.v test.sv >evidence/inputs.sha256
iverilog -V >evidence/versions 2>&1
# Icarus rejects the zero-delay path syntax. The two TDP processes
# also redeclare j at module scope. Give port B its own loop variable.
for f in *.v; do
    sed '/^[[:space:]]*specify$/,/^[[:space:]]*endspecify$/d' "$f" |
        perl -pe '$n++ if /integer j;/; s/\bj\b/j_b/g if $n == 2' >functional/"$f"
done
sha256sum functional/*.v >evidence/functional.sha256
iverilog -g2012 -s test -o x test.sv functional/*.v
vvp x >evidence/simulation
cat evidence/simulation
grep -q 'PASS ALL' evidence/simulation
