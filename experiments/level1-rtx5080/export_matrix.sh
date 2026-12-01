#!/usr/bin/env bash
# Export after GPU timing, so SQLite conversion does not overlap the benchmark.
set -euo pipefail
root=$(realpath "${1:-data/matrix}")
here=$(cd "$(dirname "$0")" && pwd)
nsys=${NSYS:-nsys}
for report in "$root"/profiles/*.nsys-rep; do
    "$nsys" export --type sqlite --force-overwrite=true --output "${report%.nsys-rep}.sqlite" "$report"
done
python "$here/trace_matrix.py" "$root/profiles" "$root/overlap.csv"
python "$here/summarize_matrix.py" "$root"
gzip -nf "$root"/profiles/*.sqlite
