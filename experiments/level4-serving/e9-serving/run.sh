#!/usr/bin/env bash
# Mixed and pure runs start in the pinned LLMServingSim checkout.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
src="$here/../e15-prefill-sensitivity"
if [[ $# == 1 && $1 == --help ]]; then
    echo "Usage: bash run.sh audit E15_RESULTS"
    echo "       bash run.sh project-v7 NEW_OUTPUT E15_RESULTS VERIFIED_E5_ROOT"
    echo "       bash run.sh project NEW_OUTPUT E15_RESULTS VERIFIED_E5"
    echo "Usage: bash run.sh {mixed|pure|report} NEW_OUTPUT [ARCHIVED_MIXED_REPORT]"
    exit 0
fi
if [[ $# == 2 && $1 == audit ]]; then
    exec python3 -B "$here/project.py" "$2"
fi
if [[ $# == 4 && $1 == project ]]; then
    exec python3 -B "$here/project.py" "$3" "$4" "$2"
fi
if [[ $# == 4 && $1 == project-v7 ]]; then
    exec python3 -B "$here/project.py" --v7 "$3" "$4" "$2"
fi
if [[ $# == 3 && $1 == report ]]; then
    mkdir "$2"
    cp "$3"/{requests,phases,components}.csv "$2/"
    python3 -B "$src/analyze_mixed.py" "$2"
    exit 0
fi
[[ $# == 2 && ( $1 == mixed || $1 == pure ) ]] || { echo "See --help" >&2; exit 2; }
[[ $(git rev-parse HEAD) == 4c7f0ad9bf72dbcb216fcb901117447fe8faa44a ]] || {
    echo "Use the pinned LLMServingSim checkout" >&2
    exit 2
}
mkdir "$2"
out=$(cd "$2" && pwd)
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
if [[ $1 == pure ]]; then
    example=RTXPRO6000/DeepSeek-V3.2-Exp-16L64E
    reference=bench/examples/$example/outputs/sim.csv
    bash bench/examples/run.sh "$example"
    git show "HEAD:$reference" | cmp - "$reference"
    for length in 4096 16384 131072; do
        for factor in stock 100 105 111 118 125; do
            python3 "$src/replay.py" "$length" "$factor" "$out/runs/$length/$factor"
        done
    done
    python3 "$src/analyze.py" "$out/report" --collect "$out/runs"
    exit 0
fi
python3 "$src/verify_mixed.py" "$out/projection-check"
for stream in bursts paws; do
    set --
    if [[ $stream == paws ]]; then set -- --paws-arrivals; fi
    python3 "$src/replay.py" 131072 stock "$out/mixed/$stream/pure/stock" "$@"
    for method in pure marginal proportional; do
        for factor in 100 105 111 118 125; do
            python3 "$src/replay.py" 131072 "$factor" "$out/mixed/$stream/$method/$factor" \
                --method "$method" "$@"
        done
    done
done
python3 "$src/analyze_mixed.py" "$out/mixed-report" --collect "$out/mixed"
