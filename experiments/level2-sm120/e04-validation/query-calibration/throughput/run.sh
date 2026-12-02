#!/usr/bin/env bash
# Check independent-load throughput after changing the scalar result latency.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
sim=$(realpath "${1:?simulator checkout}")
preset=$(realpath "${2:?preset directory}")
bin=$(realpath "${3:?directory with the archived bw0, bw1 and bw2}")
mkdir "${4:?new output directory}"
out=$(realpath "$4")
mkdir "$out/micro"
for op in 0 1 2; do
    for loops in 128 256; do
        bash "$here/../../matrix-fix/run-bandwidth.sh" \
            "$sim" "$preset" "$bin/bw$op" 128 "$loops" \
            "$out/micro/bw$op-128-$loops" preset-loads > "$out/bw$op-$loops.driver" 2>&1
    done
done
(cd "$out" && tar czf evidence.tar.gz micro/bw*/{gpgpu_inst_stats.txt,*.ptx,gpgpusim.config,identity.txt,simulation.log})
