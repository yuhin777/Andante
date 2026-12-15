#!/usr/bin/env bash
# Run from a fresh managed working directory with an immutable staging bundle.
# Size the reservation for the sum of map peaks and the largest individual STA.
set -euo pipefail
bundle=$(realpath "${1:?Supply the cluster_stage.py tarball}")
cell_limit=${2:?Supply the reviewed per-arm cell limit}
[[ $cell_limit =~ ^[1-9][0-9]*$ ]] || exit 2
for arm in native andante; do
    mkdir "$arm"
    tar xzf "$bundle" -C "$arm"
    (cd "$arm" && sha256sum -c SHA256SUMS && python3 -B cluster_screen.py "$arm")
done
map_prepare() (
    cd "$1"
    python3 -B cluster_screen.py "$1" --phase map
    python3 -B cluster_screen.py "$1" --phase prepare
)
map_prepare native & pid_n=$!
map_prepare andante & pid_a=$!
failed=0
wait "$pid_n" || failed=1
wait "$pid_a" || failed=1
if (( failed )); then
    echo "Inspect both map outputs before timing" >&2
    exit 1
fi
for arm in native andante; do
    (cd "$arm" && python3 -B cluster_screen.py "$arm" --phase sta --max-cells "$cell_limit")
done
