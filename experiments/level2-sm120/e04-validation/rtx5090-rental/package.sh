#!/usr/bin/env bash
# Build the relocatable archive from prepared payload/e4 and payload/gemm directories.
set -euo pipefail
here=$(cd -- "$(dirname -- "$0")" && pwd)
payload=$(realpath "${1:?prepared payload directory}")
archive=$(realpath -m "${2:?output archive path}")
mkdir -p "$(dirname "$archive")"
stage=$(mktemp -d)
trap 'rm -rf -- "$stage"' EXIT
kit=$stage/matpool-e4-5090
mkdir "$kit"
cp -a -- "$payload" "$kit/payload"
for family in e4 gemm; do (cd "$kit/payload/$family" && sha256sum --quiet -c SHA256SUMS); done
cp "$here"/{README.md,baselines.json,device.py,report.py,gemm-row.py,summarize-e4.py,run.sh,run-gemm.sh,run-e4.sh} "$kit/"
(cd "$kit" && find . -type f ! -path './SHA256SUMS' -print0 | LC_ALL=C sort -z | xargs -0 sha256sum >SHA256SUMS)
tar -C "$stage" -czf "$archive" matpool-e4-5090
(cd "$(dirname "$archive")" && sha256sum "$(basename "$archive")" > "$archive.sha256")
