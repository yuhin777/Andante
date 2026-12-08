#!/usr/bin/env bash
# Independent CPU diagnostics and all development boundaries. Never collect timings.
set -euo pipefail
if [[ $# != 6 ]]; then
    echo "Usage: $0 E3_RAW E1_CONTEXT_SWEEP GPU_DATA PROFILES HARDWARE NEW_OUTPUT" >&2
    exit 2
fi
e3=$(realpath "$1")
e1=$(realpath "$2")
data=$(realpath "$3")
profiles=$(realpath "$4")
db=$(realpath "$5")
mkdir -- "$6"
out=$(realpath "$6")
cd "$(dirname "$0")"
workers=${WORKERS:-1}
export PYTHONDONTWRITEBYTECODE=1
{
    printf 'source=%s\nworkers=%s\n' "${ANDANTE_REVISION:-$(git rev-parse HEAD)}" "$workers"
    date -u
    python3 --version
    uname -a
    sha256sum protocol.json "$db"
} > "$out/host.txt"
python3 -m unittest discover -v > "$out/tests.log" 2>&1 || { tail -40 "$out/tests.log"; exit 1; }
tail -4 "$out/tests.log"
python3 numerical_check.py "$data/numerical01" "$e1" "$data/fresh" "$data/forced" "$out/numerical.json"
python3 graph_floor_check.py "$data/graph_floor01" "$db" "$out/graph.json"
python3 sector_check.py "$data" "$db" "$out/sectors.json"
python3 pipe_check.py "$data/pipe01" "$db" "$out/pipe.json"
python3 indirect_check.py "$data/indirect01" "$out/indirect.json"
python3 corun_check.py "$data/corun01" "$db" "$out/corun.json"
python3 amax_check.py "$data/amax-base" "$out/amax-base.json" --database "$db"
python3 amax_check.py "$data/amax-wide" "$out/amax-wide.json" --database "$db" --wide
python3 prefix_load_check.py "$data/prefix_load01" "$out/prefix.json" --database "$db"
python3 pdl_check.py "$data/pdl" "$data/fresh" "$out/pdl.json"
for kind in stock full; do
    flag=()
    if [[ $kind == stock ]]; then flag=(--stock); fi
    python3 suite.py "$e3" "$e1" "$profiles" "$data" "$db" "$out/suite-$kind" \
        --workers "$workers" "${flag[@]}"
    (cd "$out/suite-$kind" && sha256sum -c analytical.sha256)
    python3 review_suite.py "$out/suite-$kind" "$out/review-$kind.json"
    python3 full_validation.py "$data/$kind-exact" "$db" "$out/$kind-exact" \
        --workers "$workers" "${flag[@]}"
    (cd "$out/$kind-exact" && sha256sum -c predictions.sha256)
done
(cd "$out" && find . -type f ! -name SHA256SUMS -print0 | sort -z | xargs -0 sha256sum > SHA256SUMS)
echo "Inspect suite-stock/diagnostics.json for all development gates and suite-full for the separate intervention."
