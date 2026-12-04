#!/usr/bin/env bash
# Keep failures with the shape that produced them and continue independent points.
set -eu
out=$(realpath -m "${1:-data/matrix}")
cd "$(dirname "$0")"
nsys=${NSYS:-nsys}
mkdir -p "$out"/{e1,e2,profiles,logs}
run_point() {
    local batch=$1 length=$2 rows=$3 key="b$1-h${2}k-q$3"
    local point="$out/e1/$key.json"
    python -u e01-full-batch/sweep.py --batch "$batch" --length-k "$length" --rows "$rows" --output "$out/e1" || return 1
    "$nsys" profile --force-overwrite=true --sample=none --cpuctxsw=none --trace=cuda --capture-range=cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node -o "$out/profiles/e1-$key" python e01-full-batch/sweep.py --batch "$batch" --length-k "$length" --rows "$rows" --output "$out/e1" --nsys || return 1
    python -u e02-contention/matrix.py "$point" --output "$out/e2" || return 1
    "$nsys" profile --force-overwrite=true --sample=none --cpuctxsw=none --trace=cuda --capture-range=cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node -o "$out/profiles/e2-$key" python e02-contention/matrix.py "$point" --output "$out/e2" --nsys
}
measure() {
    local key="b$1-h${2}k-q$3"
    if run_point "$@" >"$out/logs/$key.log" 2>&1; then
        echo "$key ok"
    else
        echo "$key failed"
        failed=1
    fi
}
failed=0
measure 32 1024 2048
for batch in 1 32; do
    for length in 32 64 128 256 512 1024; do
        for rows in 1024 2048; do
            if [[ "$batch $length $rows" != "32 1024 2048" ]]; then measure "$batch" "$length" "$rows"; fi
        done
    done
done
exit "$failed"
