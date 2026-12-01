#!/usr/bin/env bash
# Compare every launch, cycle count and numerical check with the frozen anchor.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
run=$(realpath "${1:?pass the completed smoke run directory}")
[[ $(cat "$run/simulation.exit") == 0 ]]
grep -E '^(kernel_name =|gpu_sim_cycle =|gpu_tot_sim_cycle =|PASS |Attention BF16 |Launching real DSv4 kernel:)' "$run/simulation.log" |
    sed -E -e 's#^PASS .*/#PASS #' -e 's/[[:blank:]]+$//' >"$run/checks.txt"
diff -u "$here/reference.txt" "$run/checks.txt"
