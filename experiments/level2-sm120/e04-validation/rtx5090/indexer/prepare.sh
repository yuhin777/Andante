#!/usr/bin/env bash
# Seal one launcher for all stock and instrumented replays.
set -euo pipefail
sparse=$(cd "$(dirname "$0")/../sparse" && pwd)
inputs=$(realpath "${1:?seed-713 and attention.o directory}")
out=$(realpath -m "${2:?new launcher directory}")
if [[ -f "$inputs/attention_row" ]]; then
    mkdir "$out"
    cp "$inputs/attention_row" "$out/attention_sim"
    cp "$inputs/attention.o" "$out/"
    cd "$out"
    awk '$2=="attention.o" || $2=="attention_sim"' "$sparse/registered.sha256" > launchers.sha256
    sha256sum -c launchers.sha256
    bash "$sparse/verify-images.sh" attention.o attention_sim > device-images.txt
else
    bash "$sparse/build.sh" --object "$inputs/attention.o" "$out"
fi
