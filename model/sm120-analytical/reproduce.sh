#!/usr/bin/env bash
# Rebuild a development report on the CPU host. Never open the blind or paper split.
set -euo pipefail
if [[ $# -lt 4 || $# -gt 5 ]]; then
    echo "Usage: $0 E3_RAW E1_CONTEXT_SWEEP GPU_DATA NEW_OUTPUT [PROFILES]" >&2
    exit 2
fi
e3=$(realpath "$1")
e1=$(realpath "$2")
data=$(realpath "$3")
profiles=$(realpath "${5:-$e1/profiles}")
mkdir -- "$4"
out=$(realpath "$4")
cd "$(dirname "$0")"
workers=${WORKERS:-1}
revision=${ANDANTE_REVISION:-$(git rev-parse HEAD)}
{
    printf 'source=%s\nworkers=%s\n' "$revision" "$workers"
    date -u
    python3 --version
    uname -a
    sha256sum protocol.json
} > "$out/host.txt"
python3 -B -m unittest discover -v > "$out/tests.log" 2>&1 || { tail -40 "$out/tests.log"; exit 1; }
tail -4 "$out/tests.log"
db="$out/hardware.json"
python3 calibrate.py "$e3" --independent "$data/cal01" --loaded "$data/latency01" \
  --dependency "$data/dep01" --cooperative "$data/sync01" --branch "$data/branch01" \
  --dispatch "$data/dispatch01" --output "$db" --validate "$out/shared.json" > "$out/calibration.log"
mkdir "$out/grids"
python3 - "$profiles" "$out/grids" <<'PY'
from development import legacy
from extract_grids import extract
from pathlib import Path
import json, sys
for name, _ in legacy():
    with (Path(sys.argv[2])/(name+".json")).open("x") as f:
        json.dump(extract(Path(sys.argv[1])/(name+".sqlite.gz")), f, indent=2)
PY
python3 mix_check.py "$data/mix01" "$db" > "$out/mixed.json"
python3 queue_check.py "$data/latency01" "$db" > "$out/queue.json"
python3 queue_check.py "$data/burst01" "$db" --bursts > "$out/bursts.json"
python3 histogram_check.py "$data/hist01" > "$out/histogram.json"
python3 vector_check.py "$data/vector01" "$db" > "$out/vector.json"
python3 dispatch_check.py "$data/dispatch01" "$db" > "$out/dispatch.json"
dev="$out/development"
python3 development.py "$e1" "$db" "$dev" --grids "$out/grids" --fresh "$data/fresh" --workers "$workers"
python3 controls.py "$data/ctrl01/controls.csv" "$data/ctrl01/controls.log" "$db" > "$dev/controls.json"
python3 kernels.py "$profiles" "$dev/predictions.json" "$db" "$dev/kernels.json" \
  --fresh "$data/fresh" --activity "$data/activity"
python3 exact_check.py "$data/forced" "$db" "$dev/exact.json"
python3 audit.py "$dev" "$profiles" "$data/fresh" "$data/ctrl01/controls.csv" "$db" "$out/shared.json"
if [[ -d $data/repeat/ctrl01 ]]; then
    python3 repeat_check.py "$data/ctrl01" "$data/repeat/ctrl01" "$db" > "$out/repeat.json"
fi
for spec in smoke:b1-h4k development:b32-h32k; do
    python3 sensitivity.py --case "${spec%:*}" --hardware "$db" --grid "$out/grids/${spec#*:}.json" \
      --workers "$workers" --out "$out/${spec%:*}-sensitivity.json"
done
(cd "$out" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
echo "Development diagnostics only. Inspect the incomplete boundaries in development/audit.json."
