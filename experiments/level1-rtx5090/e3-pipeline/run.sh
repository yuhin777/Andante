#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
points=$(realpath "$1")
out=$(realpath -m "$2")
mkdir -p "$out"/{results,profiles}
shift 2
if (($# == 0)); then set -- 1:128 32:128 1:512 32:512; fi
for spec in "$@"; do
    batch=${spec%:*}
    history=${spec#*:}
    name="b$batch-h${history}k-q1024"
    python -u "$root/pipeline.py" "$points/$name.json" "$out/results"
    nsys profile --force-overwrite=true --sample=none --cpuctxsw=none --trace=cuda \
        --capture-range=cudaProfilerApi --capture-range-end=stop --cuda-graph-trace=node \
        -o "$out/profiles/$name" python -u "$root/pipeline.py" "$points/$name.json" "$out/results" --profile
    nsys export --force-overwrite=true --type=sqlite -o "$out/profiles/$name.sqlite" "$out/profiles/$name.nsys-rep"
    python "$root/trace.py" "$out/profiles/$name.sqlite" "$out/results/$name-trace" --total-rows "$((batch * 1024))"
done
